"""Turn external time-series collections into channel-independent datasets.

Each saved dataset has a one-dimensional ``target`` column. The pretraining
loader reads that column as a single channel. Multivariate records are split
so each channel becomes its own series.
"""

import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Sequence, Value, load_from_disk

ROOT = Path(__file__).resolve().parents[1]
DEST_ROOT = ROOT / "data" / "time_series"
CHRONOS_SRC = Path("/tmp2/wwx/直接可用的数据/chronos")
GIFT_SRC = Path("/tmp2/wwx/gloaming/group_2/gift-eval-remove-nan")
TIME_SRC = Path.home() / "Desktop/code_repos/wwx/TIME_DATA"
SKIP_CHRONOS = {"weatherbench_daily_2", "weatherbench_daily_3"}

FEATURES = Features(
    {
        "target": Sequence(Value("float32")),
        "dataset": Value("string"),
        "seq_length": Value("int64"),
        "channel": Value("string"),
    }
)


def _safe_name(name: str) -> str:
    cleaned = name.strip().replace("/", "__").replace(" ", "_")
    return cleaned or "series"


def _channels(target, variate_names):
    array = np.asarray(target, dtype=np.float32)
    if array.ndim == 0 or array.size == 0:
        return []
    if array.ndim == 1:
        labels = [""]
        series = array.reshape(1, -1)
    elif array.ndim == 2:
        names = list(variate_names) if variate_names is not None else None
        if (
            names is not None
            and len(names) == array.shape[1]
            and len(names) != array.shape[0]
        ):
            array = array.T
        series = array
        labels = (
            [str(name) for name in names]
            if names is not None and len(names) == series.shape[0]
            else [str(index) for index in range(series.shape[0])]
        )
    else:
        raise ValueError(f"Expected a 1D or 2D target, found shape {array.shape}.")
    kept = []
    for label, values in zip(labels, series):
        if values.size and np.isfinite(values).any():
            kept.append((label, np.ascontiguousarray(values)))
    return kept


def copy_chronos() -> None:
    destination = DEST_ROOT / "chronos"
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for source in sorted(path for path in CHRONOS_SRC.iterdir() if path.is_dir()):
        if source.name in SKIP_CHRONOS:
            print(f"skip {source.name}", flush=True)
            continue
        target = destination / source.name
        if target.exists():
            shutil.rmtree(target)
        print(f"copy {source.name}", flush=True)
        shutil.copytree(source, target)
        copied.append(source.name)
    print(f"chronos datasets: {len(copied)}", flush=True)
    repair_nested_targets(destination)


def repair_nested_targets(destination: Path) -> None:
    """A few Chronos exports store the real series inside ``target['target']``."""
    plain = Features(
        {
            "target": Sequence(Value("float32")),
            "dataset": Value("string"),
            "seq_length": Value("int64"),
        }
    )
    for info_path in sorted(destination.glob("*/dataset_info.json")):
        info = json.loads(info_path.read_text())
        if info.get("features", {}).get("target", {}).get("_type") == "List":
            continue
        folder = info_path.parent
        loaded = load_from_disk(str(folder))
        rows = []
        for row in loaded:
            target = row["target"]
            dataset_name = row.get("dataset", folder.name)
            length = row.get("seq_length", row.get("length"))
            if isinstance(target, dict):
                dataset_name = target.get("dataset", dataset_name)
                length = target.get("seq_length", length)
                target = target["target"]
            values = np.asarray(target, dtype=np.float32).reshape(-1)
            rows.append(
                {
                    "target": values,
                    "dataset": str(dataset_name),
                    "seq_length": int(values.shape[0] if length is None else length),
                }
            )
        temporary = folder.with_name(folder.name + "_fixed")
        if temporary.exists():
            shutil.rmtree(temporary)
        print(f"repair {folder.name} ({len(rows)})", flush=True)
        Dataset.from_list(rows, features=plain).save_to_disk(str(temporary))
        shutil.rmtree(folder)
        temporary.rename(folder)


def split_gift() -> None:
    destination = DEST_ROOT / "gift_eval"
    destination.mkdir(parents=True, exist_ok=True)
    loaded = load_from_disk(str(GIFT_SRC))
    groups = defaultdict(list)
    for index, name in enumerate(loaded["dataset"]):
        groups[str(name)].append(index)
    print(f"gift-eval groups: {len(groups)}", flush=True)
    for name, indices in sorted(groups.items()):
        folder = destination / _safe_name(name)
        if folder.exists():
            shutil.rmtree(folder)
        print(f"save gift_eval/{folder.name} ({len(indices)})", flush=True)
        loaded.select(indices).save_to_disk(str(folder))


def _time_rows(loaded, dataset_name: str):
    columns = set(loaded.column_names)
    for row in loaded:
        names = row["variate_names"] if "variate_names" in columns else None
        item_id = (
            str(row["item_id"])
            if "item_id" in columns and row["item_id"] is not None
            else ""
        )
        for label, values in _channels(row["target"], names):
            channel = label or item_id
            yield {
                "target": values,
                "dataset": dataset_name,
                "seq_length": int(values.shape[0]),
                "channel": channel,
            }


def convert_time() -> None:
    destination = DEST_ROOT / "it_is_time"
    destination.mkdir(parents=True, exist_ok=True)
    sources = sorted(
        path.parent.relative_to(TIME_SRC)
        for path in TIME_SRC.rglob("dataset_info.json")
    )
    print(f"time datasets: {len(sources)}", flush=True)
    for relative in sources:
        loaded = load_from_disk(str(TIME_SRC / relative))
        name = relative.as_posix()
        rows = list(_time_rows(loaded, name))
        if not rows:
            print(f"skip empty {name}", flush=True)
            continue
        folder = destination / relative
        if folder.exists():
            shutil.rmtree(folder)
        folder.parent.mkdir(parents=True, exist_ok=True)
        print(f"save it_is_time/{name} ({len(rows)} series)", flush=True)
        Dataset.from_list(rows, features=FEATURES).save_to_disk(str(folder))


def main() -> None:
    copy_chronos()
    split_gift()
    convert_time()


if __name__ == "__main__":
    main()
