"""Mix the processed pretraining sets into four Hugging Face datasets.

Every dataset other than 5G-Xcast is kept whole. 5G-Xcast rows are added in
random order until the total reaches the disk budget. The selected rows are
shuffled and dealt into four datasets of similar size, one per training process.

Spectrum rows keep ``targets`` / ``frequency`` / ``unit`` / ``info``. Time-series
rows keep ``target``. The other column is null, so one dataset can hold both.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import DatasetInfo, Features, LargeList, Value, load_from_disk
from datasets.arrow_writer import ArrowWriter
from datasets.table import ConcatenationTable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from electrosense_to_hf import INFO_TYPE

SOURCE = Path("/data/wwx/TFSpecFormer")
TRAIN_ROOTS = (
    "AERPAW",
    "ElectroSense",
    "ElectroSense_inverse",
    "LSM_Tokenized_Full",
    "NASCTN_CBRS_SEA",
    "time_series",
    "5G_Xcast",
)
XCAST = "5G_Xcast"
EVAL_SOURCE = SOURCE / "eval_datasets"
OUTPUT = Path("/home/ps/Desktop/code_repos/wwx/TFSpecFormer/data/pretraining")
TRAIN = OUTPUT / "train"
TEST = OUTPUT / "test"
N_SHARDS = 4
SEED = 42
BUDGET = 380 * 1024**3
RESERVE = 40 * 1024**3
FLOAT_LIST = pa.large_list(pa.float32())
TARGETS_TYPE = pa.large_list(FLOAT_LIST)

FEATURES = Features(
    {
        "targets": LargeList(LargeList(Value("float32"))),
        "frequency": LargeList(Value("float32")),
        "unit": Value("string"),
        "info": {
            "source": Value("string"),
            "site": Value("string"),
            "session": Value("string"),
            "band": Value("string"),
            "region": Value("string"),
            "filename": Value("string"),
            "freq_start_mhz": Value("float64"),
            "freq_end_mhz": Value("float64"),
            "bin_hz": Value("float64"),
            "freq_axis": Value("string"),
            "n_time": Value("int32"),
            "n_freq": Value("int32"),
        },
        "target": LargeList(Value("float32")),
        "dataset": Value("string"),
        "seq_length": Value("int64"),
        "channel": Value("string"),
        "length": Value("int64"),
    }
)


def find_datasets(root: Path) -> list[Path]:
    found = []
    if (root / "dataset_info.json").is_file() or (root / "dataset_dict.json").is_file():
        return [root]
    for dirpath, dirnames, filenames in os.walk(root):
        if "dataset_info.json" in filenames or "dataset_dict.json" in filenames:
            found.append(Path(dirpath))
            dirnames.clear()
    return found


def blocks_of(path: Path) -> tuple[tuple[str, ...], list[tuple[str, int, int]]]:
    dataset = load_from_disk(str(path))
    columns = tuple(dataset.column_names)
    data = dataset.data
    blocks = []
    if isinstance(data, ConcatenationTable):
        pieces = [block[0] for block in data.blocks]
    else:
        pieces = [data]
    for piece in pieces:
        blocks.append((piece.path, int(piece.num_rows), os.path.getsize(piece.path)))
    del dataset
    return columns, blocks


def inventory() -> list[dict]:
    entries = []
    for name in TRAIN_ROOTS:
        root = SOURCE / name
        for path in find_datasets(root):
            columns, blocks = blocks_of(path)
            if "targets" in columns:
                kind = "spectrum"
            elif "target" in columns:
                kind = "series"
            else:
                print(f"skip {path}: no targets or target", flush=True)
                continue
            rows = sum(item[1] for item in blocks)
            nbytes = sum(item[2] for item in blocks)
            if rows <= 0 or nbytes <= 0:
                print(f"skip empty {path}", flush=True)
                continue
            entries.append(
                {
                    "name": name,
                    "path": str(path),
                    "kind": kind,
                    "rows": rows,
                    "bytes": nbytes,
                    "blocks": blocks,
                }
            )
        print(f"inventoried {name}", flush=True)
    return entries


def select(entries: list[dict]) -> tuple[list[dict], dict]:
    base = [item for item in entries if item["name"] != XCAST]
    xcast = [item for item in entries if item["name"] == XCAST]
    base_bytes = sum(item["bytes"] for item in base)
    if base_bytes > BUDGET:
        raise RuntimeError(
            f"Non-Xcast data is {base_bytes / 1024**3:.2f} GiB, above the {BUDGET / 1024**3:.0f} GiB budget."
        )
    order = np.random.default_rng(SEED).permutation(len(xcast))
    chosen = []
    total = base_bytes
    for index in order:
        item = xcast[int(index)]
        if total + item["bytes"] <= BUDGET:
            chosen.append(item)
            total += item["bytes"]
    selected = base + chosen
    stats = {
        "base_bytes": base_bytes,
        "xcast_bytes": sum(item["bytes"] for item in chosen),
        "xcast_kept": len(chosen),
        "xcast_seen": len(xcast),
        "total_bytes": total,
        "rows": sum(item["rows"] for item in selected),
    }
    return selected, stats


def expand(selected: list[dict]):
    paths = []
    kinds = []
    block_ids = []
    local_ids = []
    sizes = []
    for entry in selected:
        for path, nrows, nbytes in entry["blocks"]:
            block_id = len(paths)
            paths.append(path)
            kinds.append(entry["kind"])
            if nrows <= 0:
                continue
            estimate = max(nbytes // nrows, 1)
            block_ids.extend([block_id] * nrows)
            local_ids.extend(range(nrows))
            sizes.extend([estimate] * nrows)
            sizes[-1] += nbytes - estimate * nrows
    return (
        paths,
        kinds,
        np.asarray(block_ids, dtype=np.int32),
        np.asarray(local_ids, dtype=np.int32),
        np.asarray(sizes, dtype=np.int64),
    )


def assign(n_blocks, block_ids, local_ids, sizes):
    rng = np.random.default_rng(SEED)
    permutation = rng.permutation(len(sizes))
    shard_bytes = np.zeros(N_SHARDS, dtype=np.int64)
    shard_ids = np.empty(len(sizes), dtype=np.int8)
    for index in permutation:
        shard = int(shard_bytes.argmin())
        shard_ids[index] = shard
        shard_bytes[shard] += sizes[index]
    grouped = [[[] for _ in range(N_SHARDS)] for _ in range(n_blocks)]
    for index in permutation:
        grouped[int(block_ids[index])][int(shard_ids[index])].append(
            int(local_ids[index])
        )
    return grouped, shard_bytes, rng


def read_table(path: str) -> pa.Table:
    with pa.memory_map(path, "r") as source:
        return pa.ipc.open_stream(source).read_all()


def as_large_list(column: pa.ChunkedArray) -> pa.LargeListArray:
    array = column.combine_chunks()
    if not (pa.types.is_list(array.type) or pa.types.is_large_list(array.type)):
        raise TypeError(f"Expected a list of float values, found {array.type}.")
    values = array.values
    if values.type != pa.float32():
        values = values.cast(pa.float32())
    return pa.LargeListArray.from_arrays(array.offsets.cast(pa.int64()), values)


def as_targets(column: pa.ChunkedArray) -> pa.LargeListArray:
    array = column.combine_chunks()
    inner = as_large_list(pa.chunked_array([array.values]))
    return pa.LargeListArray.from_arrays(array.offsets.cast(pa.int64()), inner)


def string_column(table: pa.Table, name: str, rows: int) -> pa.Array:
    if name not in table.column_names:
        return pa.nulls(rows, pa.string())
    return table.column(name).cast(pa.string())


def int_column(table: pa.Table, name: str, rows: int) -> pa.Array:
    if name not in table.column_names:
        return pa.nulls(rows, pa.int64())
    return table.column(name).cast(pa.int64())


def project(table: pa.Table, kind: str) -> pa.Table:
    rows = table.num_rows
    if kind == "spectrum":
        columns = {
            "targets": as_targets(table.column("targets")),
            "frequency": as_large_list(table.column("frequency")),
            "unit": table.column("unit").cast(pa.string()),
            "info": table.column("info").cast(INFO_TYPE),
            "target": pa.nulls(rows, FLOAT_LIST),
            "dataset": pa.nulls(rows, pa.string()),
            "seq_length": pa.nulls(rows, pa.int64()),
            "channel": pa.nulls(rows, pa.string()),
            "length": pa.nulls(rows, pa.int64()),
        }
    elif kind == "series":
        columns = {
            "targets": pa.nulls(rows, TARGETS_TYPE),
            "frequency": pa.nulls(rows, FLOAT_LIST),
            "unit": pa.nulls(rows, pa.string()),
            "info": pa.nulls(rows, INFO_TYPE),
            "target": as_large_list(table.column("target")),
            "dataset": string_column(table, "dataset", rows),
            "seq_length": int_column(table, "seq_length", rows),
            "channel": string_column(table, "channel", rows),
            "length": int_column(table, "length", rows),
        }
    else:
        raise ValueError(kind)
    return pa.table(columns)


def write_metadata(directory: Path, examples: int, nbytes: int) -> None:
    info = DatasetInfo(
        features=FEATURES,
        dataset_size=nbytes,
        size_in_bytes=nbytes,
    )
    info.write_to_directory(directory)
    state = {
        "_data_files": [{"filename": "data-00000-of-00001.arrow"}],
        "_fingerprint": f"{SEED:08x}{examples:08x}",
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": None,
    }
    (directory / "state.json").write_text(json.dumps(state, indent=2) + "\n")


def write_shards(paths, kinds, grouped, block_order) -> list[tuple[int, int]]:
    temps = []
    writers = []
    for shard in range(N_SHARDS):
        temporary = TRAIN / f".{shard}.tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        writer = ArrowWriter(
            path=str(temporary / "data-00000-of-00001.arrow"),
            features=FEATURES,
            writer_batch_size=1,
        )
        temps.append(temporary)
        writers.append(writer)
    written = 0
    try:
        for block_id in block_order:
            indices = grouped[block_id]
            if not any(indices):
                continue
            table = read_table(paths[block_id])
            for shard, local_index in enumerate(indices):
                if not local_index:
                    continue
                part = project(
                    table.take(pa.array(local_index, type=pa.int64())), kinds[block_id]
                )
                per_row = max(part.nbytes // max(part.num_rows, 1), 1)
                batch_rows = max(1, min(part.num_rows, (32 * 1024**2) // per_row))
                writers[shard].write_table(part, writer_batch_size=batch_rows)
                written += part.nbytes
                del part
            del table
            if written:
                print(
                    f"wrote {written / 1024**3:.1f} GiB  block {block_id}",
                    flush=True,
                )
        results = [writer.finalize() for writer in writers]
    except Exception:
        for writer in writers:
            try:
                writer.close()
            except Exception:
                pass
        raise
    finalized = []
    for shard, (examples, nbytes) in enumerate(results):
        write_metadata(temps[shard], examples, nbytes)
        destination = TRAIN / str(shard)
        if destination.exists():
            shutil.rmtree(destination)
        temps[shard].rename(destination)
        finalized.append((examples, nbytes))
        print(
            f"shard {shard}: {examples} rows, {nbytes / 1024**3:.2f} GiB -> {destination}",
            flush=True,
        )
    return finalized


def copy_eval() -> None:
    TEST.mkdir(parents=True, exist_ok=True)
    for child in sorted(EVAL_SOURCE.iterdir()):
        destination = TEST / child.name
        if child.is_dir():
            if (destination / "dataset_info.json").is_file():
                print(f"skip existing eval {child.name}", flush=True)
                continue
            shutil.copytree(child, destination)
        elif not destination.exists():
            shutil.copy2(child, destination)
        print(f"eval {child.name} -> {destination}", flush=True)


def run_check() -> None:
    samples = [
        (SOURCE / "NASCTN_CBRS_SEA/Catalina-Directional/20240801", "spectrum", [0, 2]),
        (SOURCE / "time_series/chronos/taxi_30min", "series", [0, 10]),
    ]
    only_target = next(
        path
        for path in find_datasets(SOURCE / "time_series")
        if "target" in json.loads((path / "dataset_info.json").read_text())["features"]
        and len(json.loads((path / "dataset_info.json").read_text())["features"]) == 1
    )
    samples.append((only_target, "series", [0]))
    temporary = Path("/tmp/pretrain_mix_check")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    writer = ArrowWriter(
        path=str(temporary / "data-00000-of-00001.arrow"),
        features=FEATURES,
        writer_batch_size=1,
    )
    for path, kind, indices in samples:
        table = read_table(blocks_of(path)[1][0][0]).take(
            pa.array(indices, type=pa.int64())
        )
        writer.write_table(project(table, kind))
        print(f"check wrote {kind} {path.name} {indices}", flush=True)
    examples, nbytes = writer.finalize()
    write_metadata(temporary, examples, nbytes)
    loaded = load_from_disk(str(temporary))
    print(
        "check rows", loaded.num_rows, "columns", loaded.column_names, "bytes", nbytes
    )
    spectrum = loaded[0]
    series = loaded[2]
    if spectrum["targets"] is None or spectrum["target"] is not None:
        raise RuntimeError("Spectrum row did not keep targets and a null series.")
    if series["target"] is None or series["targets"] is not None:
        raise RuntimeError("Series row did not keep target and a null spectrum.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tfsformer.dataset import series_from_record

    spec = series_from_record(spectrum)
    seq = series_from_record(series)
    print("check tensors", tuple(spec.shape), tuple(seq.shape))
    shutil.rmtree(temporary)
    print("check passed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Write and reload a few rows, then stop."
    )
    args = parser.parse_args()
    if args.check:
        run_check()
        return
    if all(
        (TRAIN / str(shard) / "dataset_info.json").is_file()
        for shard in range(N_SHARDS)
    ):
        print(f"train shards already exist in {TRAIN}", flush=True)
        return
    copy_eval()
    entries = inventory()
    selected, stats = select(entries)
    print(
        "selected "
        f"{stats['total_bytes'] / 1024**3:.2f} GiB, "
        f"base {stats['base_bytes'] / 1024**3:.2f} GiB, "
        f"xcast {stats['xcast_kept']}/{stats['xcast_seen']} "
        f"({stats['xcast_bytes'] / 1024**3:.2f} GiB), "
        f"rows {stats['rows']}",
        flush=True,
    )
    available = shutil.disk_usage(TRAIN).free
    if stats["total_bytes"] > available - RESERVE:
        raise RuntimeError(
            f"Need {stats['total_bytes'] / 1024**3:.1f} GiB but only "
            f"{available / 1024**3:.1f} GiB is free after reserving {RESERVE / 1024**3:.0f} GiB."
        )
    paths, kinds, block_ids, local_ids, sizes = expand(selected)
    grouped, shard_bytes, rng = assign(len(paths), block_ids, local_ids, sizes)
    print(
        "shard plan GiB: "
        + ", ".join(f"{value / 1024**3:.2f}" for value in shard_bytes),
        flush=True,
    )
    order = rng.permutation(len(paths))
    results = write_shards(paths, kinds, grouped, order)
    manifest = {
        "seed": SEED,
        "budget_bytes": BUDGET,
        "reserve_bytes": RESERVE,
        **stats,
        "shards": [{"rows": examples, "bytes": nbytes} for examples, nbytes in results],
    }
    (TRAIN / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest -> {TRAIN / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
