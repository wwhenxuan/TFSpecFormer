"""Convert the 5G-Xcast Turku spectrum MATs into Hugging Face datasets.

The paper stores ``all_power`` as sweeps by samples. In the v7.3 file that matrix
is transposed, so the on-disk HDF5 shape is ``(frequency, time)``. Each dataset
row is restored to ``(time, frequency)`` and paired with ``freq_axis``.

One dataset is written per measurement day and band.
"""

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from electrosense_to_hf import INFO_TYPE, list_array_1d, list_array_2d

DATA_ROOT = Path("/data/wwx/TFSpecFormer")
SOURCE = DATA_ROOT / "5G_Xcast_raw"
OUTPUT = DATA_ROOT / "5G_Xcast"
BAND_SUFFIX = re.compile(r"-(\d+)\.mat$")


def band_number(path: Path) -> str:
    """Map ``spectrum_measurements_YYMMDD-6N.mat`` onto bands 1–5.

    ``150126`` stores bands 3–5 in directories named ``63``, ``64``, and ``65``.
    The suffix on the MAT name is the stable band id: 61 is band 1.
    """
    match = BAND_SUFFIX.search(path.name)
    if match is None:
        raise ValueError(f"{path.name} has no band suffix.")
    suffix = int(match.group(1))
    if not 61 <= suffix <= 65:
        raise ValueError(f"{path.name} band suffix {suffix} is outside 61–65.")
    return str(suffix - 60)


def matlab_string(handle: h5py.File, ref) -> str:
    return "".join(chr(int(code)) for code in np.array(handle[ref]).ravel())


def read_power(dataset: h5py.Dataset, time_step: int = 1024) -> np.ndarray:
    """Return ``(time, frequency)`` float32. HDF5 stores ``(frequency, time)``."""
    n_freq, n_time = dataset.shape
    power = np.empty((n_time, n_freq), dtype=np.float32)
    for start in range(0, n_time, time_step):
        stop = min(start + time_step, n_time)
        block = dataset[:, start:stop]
        power[start:stop] = np.asarray(block, dtype=np.float32).T
    return power


def first_csv_power(path: Path, freq_mhz: np.ndarray) -> np.ndarray:
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        row = next(reader)
    header_mhz = []
    for cell in header:
        try:
            header_mhz.append(float(cell))
        except ValueError:
            header_mhz.append(np.nan)
    header_mhz = np.asarray(header_mhz, dtype=np.float64)
    start = None
    for index in range(len(header_mhz) - 1):
        if (
            abs(header_mhz[index] - freq_mhz[0]) < 1e-6
            and abs(header_mhz[index + 1] - freq_mhz[1]) < 1e-6
        ):
            start = index
            break
    if start is None:
        raise ValueError(f"{path.name} has no frequency header matching freq_axis.")
    values = np.asarray(
        [float(cell) for cell in row[start : start + freq_mhz.size]], dtype=np.float64
    )
    if values.shape != freq_mhz.shape:
        raise ValueError(f"{path.name} power row does not match freq_axis.")
    return values


def convert_mat(path: Path) -> tuple[Dataset, dict, float]:
    day = path.parent.parent.name
    band = band_number(path)
    with h5py.File(path, "r") as handle:
        freq_mhz = np.array(handle["freq_axis"]).ravel().astype(np.float64)
        time = np.array(handle["all_time"]).ravel()
        n_freq, n_time = handle["all_power"].shape
        if freq_mhz.size != n_freq:
            raise ValueError(
                f"{path.name} freq_axis length {freq_mhz.size} != {n_freq}."
            )
        if time.size != n_time:
            raise ValueError(f"{path.name} all_time length {time.size} != {n_time}.")
        if not np.all(np.diff(freq_mhz) > 0):
            raise ValueError(f"{path.name} frequency axis is not increasing.")
        # 170126 has one datenum jump and 180125 freezes its clock. Those
        # fields are not sweep order. Order is the HDF5 column order, checked
        # against the first CSV below.
        if time.size > 1 and not np.all(np.diff(time) > 0):
            print(f"warning: {path.name} timestamps are not strictly increasing")
        start = float(np.array(handle["start_freq"]).ravel()[0])
        stop = float(np.array(handle["stop_freq"]).ravel()[0])
        if abs(freq_mhz[0] - start) > 1e-4 or abs(freq_mhz[-1] - stop) > 1e-3:
            raise ValueError(f"{path.name} freq_axis does not match start/stop.")
        rbw_khz = float(np.array(handle["rbw"]).ravel()[0])
        sweep = float(np.array(handle["sweep_time"]).ravel()[0])
        csv_name = matlab_string(handle, handle["csv_file_list"][0, 0])
        power = read_power(handle["all_power"])
    expected = first_csv_power(path.parent / csv_name, freq_mhz)
    if not np.allclose(power[0], expected):
        raise ValueError(f"{path.name} first sweep does not match {csv_name}.")
    if not np.isfinite(power).all():
        raise ValueError(f"{path.name} contains non-finite power values.")

    info = {
        "source": "5G-Xcast",
        "site": "Turku",
        "session": day,
        "band": band,
        "region": "Turku",
        "filename": path.name,
        "freq_start_mhz": float(freq_mhz[0]),
        "freq_end_mhz": float(freq_mhz[-1]),
        "bin_hz": rbw_khz * 1e3,
        "freq_axis": "measured",
        "n_time": int(power.shape[0]),
        "n_freq": int(power.shape[1]),
    }
    table = pa.table(
        {
            "targets": list_array_2d([power], np.float32),
            "frequency": list_array_1d([freq_mhz * 1e6], np.float32),
            "unit": pa.array(["dBm"]),
            "info": pa.array([info], type=INFO_TYPE),
        }
    )
    del power
    return Dataset(table), info, sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source = args.source
    output = args.output
    mats = sorted(source.glob("*/*/*.mat"))
    if not mats:
        raise FileNotFoundError(f"No MAT files found in {source}.")
    output.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(mats, start=1):
        day = path.parent.parent.name
        band = band_number(path)
        destination = output / day / f"band{band}"
        if (destination / "dataset_info.json").is_file():
            print(f"[{index}/{len(mats)}] skip {destination}")
            continue
        free = shutil.disk_usage(output).free
        if free < 12 * 1024**3:
            raise RuntimeError(
                f"Only {free / 1024**3:.1f} GB free; stopping before {path.name}."
            )
        dataset, info, sweep = convert_mat(path)
        temporary = output / f".{day}-band{band}.tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        dataset.save_to_disk(temporary)
        del dataset
        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(destination)
        print(
            f"[{index}/{len(mats)}] {day}/band{band}: "
            f"({info['n_time']}, {info['n_freq']}) "
            f"{info['freq_start_mhz']:.3f}-{info['freq_end_mhz']:.3f} MHz "
            f"sweep={sweep:.3f}s -> {destination}",
            flush=True,
        )


if __name__ == "__main__":
    main()
