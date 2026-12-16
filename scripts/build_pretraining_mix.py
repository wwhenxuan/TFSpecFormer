"""Rebuild the four pretraining shards.

5G-Xcast is left out. AERPAW spectra are cut along frequency into pieces of
at most 1024 bins. Any spectrum or series whose time length is 32 or shorter
is dropped, as are spectra with no frequency bins.

Shards 0, 1 and 2 each receive one third of a shuffled pool of AERPAW pieces,
LSM spectra and NASCTN spectra, plus a full copy of ElectroSense,
ElectroSense_inverse and the time-series collection. Shard 3 receives only
that shared copy.
"""

from __future__ import annotations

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
from electrosense_to_hf import INFO_TYPE, list_array_1d, list_array_2d

SOURCE = Path("/data/wwx/TFSpecFormer")
SPLIT_ROOTS = ("AERPAW", "LSM_Tokenized_Full", "NASCTN_CBRS_SEA")
SHARED_ROOTS = ("ElectroSense", "ElectroSense_inverse", "time_series")
FREQ_SPLIT = "AERPAW"
OUTPUT = Path("/home/ps/Desktop/code_repos/wwx/TFSpecFormer/data/pretraining")
TRAIN = OUTPUT / "train"
N_SHARDS = 4
N_SPLIT_SHARDS = 3
MAX_FREQ = 1024
MIN_TIME = 32
SEED = 42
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
    return sorted(found)


def blocks_of(path: Path) -> tuple[str, list[tuple[str, int]]]:
    dataset = load_from_disk(str(path))
    columns = dataset.column_names
    if "targets" in columns:
        kind = "spectrum"
    elif "target" in columns:
        kind = "series"
    else:
        raise ValueError(f"{path} has neither 'targets' nor 'target'.")
    data = dataset.data
    if isinstance(data, ConcatenationTable):
        pieces = [block[0] for block in data.blocks]
    else:
        pieces = [data]
    blocks = []
    for piece in pieces:
        if not piece.path:
            raise RuntimeError(f"{path} has an in-memory Arrow block.")
        blocks.append((piece.path, int(piece.num_rows)))
    del dataset
    return kind, blocks


def read_table(path: str) -> pa.Table:
    with pa.memory_map(path, "r") as source:
        return pa.ipc.open_stream(source).read_all()


def list_lengths(column: pa.ChunkedArray) -> np.ndarray:
    """Length of each outer list, read from offsets only."""
    parts = []
    for chunk in column.chunks:
        count = len(chunk)
        if count == 0:
            continue
        offsets = chunk.offsets.to_numpy(zero_copy_only=False)
        base = int(getattr(chunk, "offset", 0))
        window = offsets[base : base + count + 1]
        parts.append(np.diff(window.astype(np.int64, copy=False)))
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate(parts)


def freq_counts(table: pa.Table) -> np.ndarray:
    info = table.column("info")
    if isinstance(info, pa.ChunkedArray):
        info = info.combine_chunks()
    return (
        info.field("n_freq")
        .fill_null(-1)
        .to_numpy(zero_copy_only=False)
        .astype(np.int64, copy=False)
    )


def freq_slices(n_freq: int, width: int = MAX_FREQ) -> list[tuple[int, int]]:
    if n_freq < 1:
        return []
    return [(start, min(start + width, n_freq)) for start in range(0, n_freq, width)]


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
    info = DatasetInfo(features=FEATURES, dataset_size=nbytes, size_in_bytes=nbytes)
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


def _clean_info(info: dict, n_time: int, freq_hz: np.ndarray, filename: str) -> dict:
    cleaned = {field.name: info.get(field.name) for field in INFO_TYPE}
    cleaned["n_time"] = int(n_time)
    cleaned["n_freq"] = int(freq_hz.size)
    cleaned["freq_start_mhz"] = float(freq_hz[0] / 1e6)
    cleaned["freq_end_mhz"] = float(freq_hz[-1] / 1e6)
    cleaned["filename"] = filename
    cleaned["band"] = f"{cleaned['freq_start_mhz']:.3f}-{cleaned['freq_end_mhz']:.3f}"
    if freq_hz.size > 1:
        cleaned["bin_hz"] = float((freq_hz[-1] - freq_hz[0]) / (freq_hz.size - 1))
    return cleaned


def spectrum_matrix(column: pa.ChunkedArray, row: int) -> np.ndarray:
    array = column.combine_chunks()
    outer = array.offsets.to_numpy()
    base = int(getattr(array, "offset", 0))
    start, stop = int(outer[base + row]), int(outer[base + row + 1])
    steps = array.values.slice(start, stop - start)
    offsets = steps.offsets.to_numpy()
    widths = np.diff(offsets.astype(np.int64, copy=False))
    if len(widths) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n_freq = int(widths[0])
    if np.any(widths != n_freq):
        raise ValueError(f"Row {row} has a ragged frequency axis.")
    flat = steps.values.slice(int(offsets[0]), int(offsets[-1] - offsets[0]))
    values = np.asarray(flat.to_numpy(zero_copy_only=False), dtype=np.float32)
    return values.reshape(len(widths), n_freq)


def frequency_vector(column: pa.ChunkedArray, row: int) -> np.ndarray:
    array = column.combine_chunks()
    outer = array.offsets.to_numpy()
    base = int(getattr(array, "offset", 0))
    start, stop = int(outer[base + row]), int(outer[base + row + 1])
    values = array.values.slice(start, stop - start)
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.float32)


def sliced_spectrum(
    power: np.ndarray, freq_hz: np.ndarray, info: dict, start: int, stop: int
):
    piece = np.ascontiguousarray(power[:, start:stop])
    freq = np.ascontiguousarray(freq_hz[start:stop])
    filename = str(info.get("filename") or "")
    filename = f"{filename}#f{start}:{stop}"
    updated = _clean_info(info, piece.shape[0], freq, filename)
    table = pa.table(
        {
            "targets": list_array_2d([piece], np.float32),
            "frequency": list_array_1d([freq], np.float32),
            "unit": pa.array([info.get("unit") or "dBm"]),
            "info": pa.array([updated], type=INFO_TYPE),
        }
    )
    return project(table, "spectrum"), piece.shape


class Writers:
    def __init__(self, root: Path):
        self.temps = []
        self.writers = []
        self.rows = np.zeros(N_SHARDS, dtype=np.int64)
        self.checks = {}
        self.aerpaw = {}
        for shard in range(N_SHARDS):
            temporary = root / f".{shard}.tmp"
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir(parents=True)
            writer = ArrowWriter(
                path=str(temporary / "data-00000-of-00001.arrow"),
                features=FEATURES,
                writer_batch_size=1,
            )
            self.temps.append(temporary)
            self.writers.append(writer)

    def emit(self, shard: int, table: pa.Table, check=None) -> None:
        if table.num_rows == 0:
            return
        if check is not None and check[0] == "AERPAW" and shard not in self.aerpaw:
            self.aerpaw[shard] = (int(self.rows[shard]), check)
        if check is not None and shard not in self.checks:
            self.checks[shard] = (int(self.rows[shard]), check)
        per_row = max(table.nbytes // table.num_rows, 1)
        batch_rows = max(1, min(table.num_rows, (32 * 1024**2) // per_row))
        self.writers[shard].write_table(table, writer_batch_size=batch_rows)
        self.rows[shard] += table.num_rows

    def emit_all(self, table: pa.Table) -> None:
        for shard in range(N_SHARDS):
            self.emit(shard, table)

    def finish(self, root: Path) -> list[tuple[int, int]]:
        results = [writer.finalize() for writer in self.writers]
        finalized = []
        for shard, (examples, nbytes) in enumerate(results):
            if examples != int(self.rows[shard]):
                raise RuntimeError(
                    f"Shard {shard} wrote {examples} rows, expected {int(self.rows[shard])}."
                )
            write_metadata(self.temps[shard], examples, nbytes)
            finalized.append((examples, nbytes))
        for shard, (examples, nbytes) in enumerate(finalized):
            destination = root / str(shard)
            if destination.exists():
                shutil.rmtree(destination)
            self.temps[shard].rename(destination)
            print(
                f"shard {shard}: {examples} rows, {nbytes / 1024**3:.2f} GiB -> {destination}",
                flush=True,
            )
        return finalized


def inventory(names: tuple[str, ...], split: bool):
    blocks = []
    n_samples = 0
    dropped_short = 0
    dropped_empty = 0
    nbytes = 0
    for name in names:
        root = SOURCE / name
        kept_rows = 0
        for dataset_path in find_datasets(root):
            dataset = load_from_disk(str(dataset_path))
            columns = dataset.column_names
            if "targets" in columns:
                kind = "spectrum"
            elif "target" in columns:
                kind = "series"
            else:
                raise ValueError(f"{dataset_path} has neither 'targets' nor 'target'.")
            data = dataset.data
            if isinstance(data, ConcatenationTable):
                pieces = [block[0] for block in data.blocks]
            else:
                pieces = [data]
            time_column = "targets" if kind == "spectrum" else "target"
            for piece in pieces:
                nrows = int(piece.num_rows)
                if nrows <= 0:
                    continue
                if not piece.path:
                    raise RuntimeError(f"{dataset_path} has an in-memory Arrow block.")
                local_time = list_lengths(piece.column(time_column))
                if kind == "spectrum":
                    local_freq = freq_counts(piece)
                else:
                    local_freq = np.ones(nrows, dtype=np.int64)
                if len(local_time) != nrows or len(local_freq) != nrows:
                    raise RuntimeError(
                        f"{piece.path} length metadata does not match its rows."
                    )
                pieces_here = []
                for row in range(nrows):
                    if int(local_time[row]) <= MIN_TIME:
                        dropped_short += 1
                        continue
                    if kind == "spectrum" and int(local_freq[row]) < 1:
                        dropped_empty += 1
                        continue
                    if split and name == FREQ_SPLIT:
                        spans = freq_slices(int(local_freq[row]))
                    else:
                        spans = [(None, None)]
                    for start, stop in spans:
                        pieces_here.append(
                            (row, n_samples if split else None, start, stop)
                        )
                        width = (
                            int(local_freq[row]) if start is None else int(stop - start)
                        )
                        if kind == "series":
                            width = 1
                        nbytes += int(local_time[row]) * width * 4
                        if split:
                            n_samples += 1
                        kept_rows += 1
                if pieces_here:
                    blocks.append(
                        {
                            "path": piece.path,
                            "kind": kind,
                            "name": name,
                            "pieces": pieces_here,
                        }
                    )
            del dataset
        print(f"inventoried {name}: kept rows {kept_rows}", flush=True)
    return blocks, n_samples, dropped_short, dropped_empty, nbytes


def assign_split(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Shuffle samples, then cut that order into three nearly equal groups."""
    shard = np.empty(n_samples, dtype=np.int8)
    order = rng.permutation(n_samples)
    for group, indices in enumerate(np.array_split(order, N_SPLIT_SHARDS)):
        shard[indices] = group
    return shard


def emit_block(writers: Writers, block: dict, shard_of: np.ndarray | None) -> None:
    table = read_table(block["path"])
    if block["name"] == FREQ_SPLIT:
        infos = table.column("info").to_pylist()
        units = table.column("unit").to_pylist()
        by_row: dict[int, list[tuple]] = {}
        for row, sample, start, stop in block["pieces"]:
            by_row.setdefault(row, []).append((sample, start, stop))
        for row, chunks in by_row.items():
            power = spectrum_matrix(table.column("targets"), row)
            freq = frequency_vector(table.column("frequency"), row)
            if power.shape[1] != freq.size:
                raise RuntimeError(
                    f"{block['path']} row {row} frequency axis does not match targets."
                )
            info = dict(infos[row])
            info["unit"] = units[row] or "dBm"
            for sample, start, stop in chunks:
                part, shape = sliced_spectrum(power, freq, info, start, stop)
                if shape[0] <= MIN_TIME or not 1 <= shape[1] <= MAX_FREQ:
                    raise RuntimeError(
                        f"Bad AERPAW piece {shape} from {block['path']}."
                    )
                writers.emit(
                    int(shard_of[sample]),
                    part,
                    check=("AERPAW", shape[0], shape[1]),
                )
        del table
        return

    grouped: dict[int | None, list[int]] = {}
    for row, sample, _start, _stop in block["pieces"]:
        shard = None if shard_of is None else int(shard_of[sample])
        grouped.setdefault(shard, []).append(row)
    for shard, rows in grouped.items():
        part = project(table.take(pa.array(rows, type=pa.int64())), block["kind"])
        if shard is None:
            writers.emit_all(part)
        else:
            writers.emit(shard, part, check=(block["name"], None, None))
    del table


def build() -> None:
    TRAIN.mkdir(parents=True, exist_ok=True)
    split_blocks, n_split, split_short, split_empty, split_bytes = inventory(
        SPLIT_ROOTS, True
    )
    shared_blocks, _, shared_short, shared_empty, shared_bytes = inventory(
        SHARED_ROOTS, False
    )
    rng = np.random.default_rng(SEED)
    shard_of = assign_split(n_split, rng)
    counts = np.bincount(shard_of, minlength=N_SPLIT_SHARDS)
    print(
        "split samples "
        + ", ".join(
            f"shard {shard}={int(count)}" for shard, count in enumerate(counts)
        ),
        flush=True,
    )
    print(
        f"dropped short={split_short + shared_short} empty_freq={split_empty + shared_empty}",
        flush=True,
    )
    needed = split_bytes + shared_bytes * N_SHARDS
    free = shutil.disk_usage(TRAIN).free
    print(
        f"estimate {needed / 1024**3:.1f} GiB, free {free / 1024**3:.1f} GiB",
        flush=True,
    )
    if needed > free - RESERVE:
        raise RuntimeError(
            f"Need about {needed / 1024**3:.1f} GiB but only "
            f"{free / 1024**3:.1f} GiB is free after reserving {RESERVE / 1024**3:.0f} GiB."
        )
    writers = Writers(TRAIN)
    try:
        for block in shared_blocks:
            if block["pieces"]:
                emit_block(writers, block, None)
                print(
                    f"shared {block['name']} {Path(block['path']).parent.name}",
                    flush=True,
                )
        for block in split_blocks:
            if block["pieces"]:
                emit_block(writers, block, shard_of)
                print(
                    f"split {block['name']} {Path(block['path']).parent.name}",
                    flush=True,
                )
        results = writers.finish(TRAIN)
    except Exception:
        for writer in writers.writers:
            try:
                writer.close()
            except Exception:
                pass
        raise
    manifest = {
        "seed": SEED,
        "min_time_exclusive": MIN_TIME,
        "max_aerpaw_freq": MAX_FREQ,
        "excluded": ["5G_Xcast"],
        "split_roots": list(SPLIT_ROOTS),
        "shared_roots": list(SHARED_ROOTS),
        "split_samples": [int(value) for value in counts],
        "dropped_short": split_short + shared_short,
        "dropped_empty_freq": split_empty + shared_empty,
        "shards": [
            {
                "rows": examples,
                "bytes": nbytes,
                "shared_only": shard == N_SHARDS - 1,
            }
            for shard, (examples, nbytes) in enumerate(results)
        ],
    }
    (TRAIN / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if set(writers.aerpaw) != set(range(N_SPLIT_SHARDS)):
        raise RuntimeError(
            f"AERPAW pieces did not reach every split shard: {writers.aerpaw}."
        )
    verify(writers.checks, writers.aerpaw)
    print(f"manifest -> {TRAIN / 'manifest.json'}", flush=True)


def verify(checks: dict, aerpaw: dict) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tfsformer.dataset import series_from_record

    for shard, (index, (source, _n_time, n_freq)) in checks.items():
        loaded = load_from_disk(str(TRAIN / str(shard)))
        row = loaded[index]
        array = series_from_record(row)
        if array.shape[-1] <= MIN_TIME:
            raise RuntimeError(
                f"Shard {shard} row {index} time length is {array.shape[-1]}."
            )
        info = row.get("info") or {}
        if shard == N_SHARDS - 1 and info.get("source") in {
            "AERPAW",
            "LSM",
            "NASCTN-CBRS",
        }:
            raise RuntimeError("Shard 3 contains a split-only spectrum.")
        if source == "AERPAW":
            if array.shape[0] > MAX_FREQ or array.shape[0] != n_freq:
                raise RuntimeError(
                    f"Shard {shard} AERPAW row has shape {tuple(array.shape)}, expected freq {n_freq}."
                )
        del loaded
        print(
            f"verified shard {shard} row {index} {source} {tuple(array.shape)}",
            flush=True,
        )
    for shard, (index, (_source, _n_time, n_freq)) in aerpaw.items():
        loaded = load_from_disk(str(TRAIN / str(shard)))
        array = series_from_record(loaded[index])
        if (
            array.shape[-1] <= MIN_TIME
            or array.shape[0] != n_freq
            or array.shape[0] > MAX_FREQ
        ):
            raise RuntimeError(
                f"Shard {shard} AERPAW check failed: {tuple(array.shape)}."
            )
        del loaded
        print(
            f"verified AERPAW shard {shard} row {index} {tuple(array.shape)}",
            flush=True,
        )


def run_check() -> None:
    slices = freq_slices(98868)
    if len(slices) != 97 or slices[0] != (0, 1024) or slices[-1] != (98304, 98868):
        raise RuntimeError(f"Unexpected AERPAW slices: {len(slices)} {slices[-1]}")
    if any(stop - start > MAX_FREQ for start, stop in slices):
        raise RuntimeError("A frequency slice exceeds 1024 bins.")
    kept = np.array([33, 32, 1, 256])
    if not (kept > MIN_TIME).tolist() == [True, False, False, True]:
        raise RuntimeError("Time filter is wrong.")
    path = SOURCE / "NASCTN_CBRS_SEA/Catalina-Directional/20240801"
    table = read_table(blocks_of(path)[1][0][0])
    lengths = list_lengths(table.column("targets"))
    infos = freq_counts(table)
    if len(lengths) != 5 or np.any(lengths <= MIN_TIME) or np.any(infos != 2250):
        raise RuntimeError(f"NASCTN probe failed: {lengths} {infos}")
    print("check passed", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check the split rules, then stop."
    )
    args = parser.parse_args()
    if args.check:
        run_check()
        return
    build()


if __name__ == "__main__":
    main()
