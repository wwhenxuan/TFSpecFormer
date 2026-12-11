"""Reverse ElectroSense spectra along time and write ElectroSense_inverse.

``targets`` are stored as ``(time, frequency)``. Reversing axis 0 flips the
timestamp order and leaves the frequency axis unchanged.
"""

import shutil
from pathlib import Path

import numpy as np
from datasets import Dataset, load_from_disk


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "ElectroSense"
DEST = ROOT / "data" / "ElectroSense_inverse"


def reverse_time(targets, n_time: int) -> np.ndarray:
    array = np.asarray(targets, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D spectrum, found shape {array.shape}.")
    if array.shape[0] == n_time:
        flipped = array[::-1]
    elif array.shape[1] == n_time:
        flipped = array[:, ::-1]
    else:
        raise ValueError(f"Neither axis matches n_time={n_time}: shape {array.shape}.")
    return np.ascontiguousarray(flipped)


def convert_one(source: Path, destination: Path) -> int:
    loaded = load_from_disk(str(source))
    rows = []
    for row in loaded:
        info = dict(row["info"])
        targets = reverse_time(row["targets"], int(info["n_time"]))
        rows.append(
            {
                "targets": targets,
                "frequency": np.asarray(row["frequency"], dtype=np.float32),
                "unit": row["unit"],
                "info": info,
            }
        )
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows, features=loaded.features).save_to_disk(str(destination))
    return len(rows)


def main() -> None:
    sources = sorted(path.parent for path in SOURCE.rglob("dataset_info.json"))
    print(f"datasets: {len(sources)}", flush=True)
    total = 0
    for source in sources:
        relative = source.relative_to(SOURCE)
        count = convert_one(source, DEST / relative)
        total += count
        print(f"saved {relative} ({count})", flush=True)
    print(f"rows: {total}", flush=True)


if __name__ == "__main__":
    main()
