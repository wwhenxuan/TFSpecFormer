"""Convert NASCTN CBRS SEA PSD tables into Hugging Face datasets.

Each CSV is one day and one capture statistic. The first column is the sweep
time and every other column is a frequency in Hz. Values are PSD in dBm/Hz.
Rows stay in time order and columns stay in frequency order, so ``targets``
has shape ``(time, frequency)``.

One dataset is written per calendar day. The five statistics are five rows,
not one stacked array.
"""

import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from electrosense_to_hf import INFO_TYPE, list_array_1d, list_array_2d

SOURCES = (
    Path("/data/wwx/TFSpecFormer/NASCTN_CBRS_SEA_DATA/PSD"),
    Path(
        "/data/wwx/TFSpecFormer/NASCTN_CBRS_Catalina-Directional_2025-02-13_to_2025-06-27/PSD"
    ),
)
OUTPUT = Path("/data/wwx/TFSpecFormer/NASCTN_CBRS_SEA")
STATS = ("mean", "median", "max", "95th_percentile", "99th_percentile")
SITE = "Catalina-Directional"
N_FREQ = 2250
BIN_HZ = 80_000.0


def parse_name(path: Path) -> tuple[str, str]:
    stem = path.stem
    date, rest = stem.split("_", 1)
    for stat in STATS:
        suffix = f"_{stat}"
        if rest.endswith(suffix) and rest[: -len(suffix)] == SITE:
            return date, stat
    raise ValueError(f"Unexpected PSD name: {path.name}")


def read_psd(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if header[0] != "sweep_timestamp":
            raise ValueError(f"{path.name} has no sweep_timestamp column.")
        frequency = np.asarray(header[1:], dtype=np.float64)
        if frequency.shape != (N_FREQ,) or not np.all(np.diff(frequency) == BIN_HZ):
            raise ValueError(
                f"{path.name} frequency axis is not a {BIN_HZ:.0f} Hz grid."
            )
        times = []
        rows = []
        for row in reader:
            if len(row) != N_FREQ + 1:
                raise ValueError(f"{path.name} has a row of width {len(row)}.")
            times.append(row[0])
            rows.append(row[1:])
    if not times:
        raise ValueError(f"{path.name} has no sweeps.")
    order = np.argsort(np.asarray(times), kind="stable")
    if len(set(times)) != len(times):
        raise ValueError(f"{path.name} has duplicate sweep timestamps.")
    if not np.array_equal(order, np.arange(len(times))):
        print(f"  sort {path.name} by sweep timestamp", flush=True)
        rows = [rows[index] for index in order]
    power = np.asarray(rows, dtype=np.float32)
    if power.shape != (len(times), N_FREQ) or not np.isfinite(power).all():
        raise ValueError(f"{path.name} PSD is not a finite (time, frequency) array.")
    return power, frequency


def convert_day(date: str, paths: dict[str, Path], frequency: np.ndarray) -> None:
    session = date.replace("-", "")
    destination = OUTPUT / SITE / session
    if (destination / "dataset_info.json").is_file():
        print(f"skip {destination}", flush=True)
        return
    missing = [stat for stat in STATS if stat not in paths]
    if missing:
        raise ValueError(f"{date} is missing {missing}.")
    powers = []
    infos = []
    for stat in STATS:
        power, freq = read_psd(paths[stat])
        if not np.array_equal(freq, frequency):
            raise ValueError(f"{paths[stat].name} frequency axis differs.")
        powers.append(power)
        infos.append(
            {
                "source": "NASCTN-CBRS",
                "site": SITE,
                "session": session,
                "band": stat,
                "region": "Catalina",
                "filename": paths[stat].name,
                "freq_start_mhz": float(frequency[0] / 1e6),
                "freq_end_mhz": float(frequency[-1] / 1e6),
                "bin_hz": BIN_HZ,
                "freq_axis": "measured",
                "n_time": int(power.shape[0]),
                "n_freq": int(power.shape[1]),
            }
        )
    freq32 = np.ascontiguousarray(frequency, dtype=np.float32)
    if not np.all(np.diff(freq32.astype(np.float64)) > 0):
        raise ValueError("Frequency axis is not increasing in float32 Hz.")
    table = pa.table(
        {
            "targets": list_array_2d(powers, np.float32),
            "frequency": list_array_1d([frequency] * len(STATS), np.float32),
            "unit": pa.array(["dBm/Hz"] * len(STATS)),
            "info": pa.array(infos, type=INFO_TYPE),
        }
    )
    temporary = OUTPUT / f".{session}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    Dataset(table).save_to_disk(temporary)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)
    shapes = ", ".join(
        f"{stat} {tuple(power.shape)}" for stat, power in zip(STATS, powers)
    )
    print(f"{SITE}/{session}: {shapes} -> {destination}", flush=True)


def main() -> None:
    grouped: dict[str, dict[str, Path]] = defaultdict(dict)
    for source in SOURCES:
        for path in sorted(source.glob("*.csv")):
            date, stat = parse_name(path)
            if stat in grouped[date]:
                raise ValueError(f"{date} {stat} appears twice.")
            grouped[date][stat] = path
    if not grouped:
        raise FileNotFoundError("No PSD CSVs found.")
    _, frequency = read_psd(next(iter(grouped[sorted(grouped)[0]].values())))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dates = sorted(grouped)
    for index, date in enumerate(dates, start=1):
        print(f"[{index}/{len(dates)}] {date}", flush=True)
        convert_day(date, grouped[date], frequency)


if __name__ == "__main__":
    main()
