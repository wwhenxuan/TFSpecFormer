"""Convert AERPAW SigMF sweeps into Hugging Face datasets.

Each ``.sigmf-data`` file is one sweep: 98,868 little-endian float32 power
samples along frequency, in dBm. The frequency centers live in that file's
``.sigmf-meta`` as ``dataset:frequency_axis_MHz``. Sweeps from one node and
one calendar day become one row of shape ``(time, frequency)``, ordered by
the filename timestamp. Days stay in separate datasets so a gap is not filled
in.

``dataset:site`` selects the node. The annotation label is not used: the
released metadata writes ``LW1`` on the CC1 and CC2 sweeps as well.

After every day of a node is saved, that node's SigMF directory is moved to
``/data/wwx/AERPAW``.
"""

import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from electrosense_to_hf import INFO_TYPE, list_array_1d, list_array_2d

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "AERPAW"
OUTPUT = ROOT / "data" / "AERPAW_hf"
ARCHIVE = Path("/data/wwx/AERPAW")
N_FREQ = 98868
DATA_BYTES = N_FREQ * 4
MIN_FREE_BYTES = 8 * 1024**3

# Folder name on disk, node id from dataset:site.
GROUPS = (
    ("ResultsLW1Feb2022_SigMF", "LW1"),
    ("SigMF", "CC1"),
    ("ResultsCC2Feb2022_SigMF", "CC2"),
)

SITE_RE = re.compile(rb'"dataset:site": "([^"]+)"')
DATATYPE_RE = re.compile(rb'"core:datatype": "([^"]+)"')
DATETIME_RE = re.compile(
    rb'"core:datetime": "(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})([^"]*)"'
)
NAME_RE = re.compile(
    r"results_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})\.sigmf-data$"
)


def read_frequency_hz(meta_path: Path) -> np.ndarray:
    with meta_path.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    global_meta = meta["global"]
    if global_meta.get("core:datatype") != "rf32_le":
        raise ValueError(f"{meta_path.name} datatype is not rf32_le.")
    if int(global_meta.get("dataset:num_bins", -1)) != N_FREQ:
        raise ValueError(f"{meta_path.name} num_bins is not {N_FREQ}.")
    freq_mhz = np.asarray(global_meta["dataset:frequency_axis_MHz"], dtype=np.float64)
    if freq_mhz.shape != (N_FREQ,):
        raise ValueError(f"{meta_path.name} frequency axis length is {freq_mhz.size}.")
    if not np.all(np.diff(freq_mhz) > 0):
        raise ValueError(f"{meta_path.name} frequency axis is not increasing.")
    return freq_mhz * 1e6


def check_meta(meta_path: Path, site: str, stamp: str) -> None:
    """Check site, datatype, and timestamp without parsing the frequency array."""
    with meta_path.open("rb") as handle:
        head = handle.read(700)
        handle.seek(-800, 2)
        tail = handle.read(800)
    found_site = SITE_RE.search(head)
    found_type = DATATYPE_RE.search(head)
    found_time = DATETIME_RE.search(tail)
    if found_site is None or found_site.group(1).decode() != site:
        raise ValueError(f"{meta_path.name} site is not {site}.")
    if found_type is None or found_type.group(1) != b"rf32_le":
        raise ValueError(f"{meta_path.name} datatype is not rf32_le.")
    if found_time is None or found_time.group(1).decode() != stamp:
        raise ValueError(f"{meta_path.name} capture time does not match the filename.")


def sweeps_by_day(folder: Path, site: str) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in folder.glob("*.sigmf-data"):
        match = NAME_RE.search(path.name)
        if match is None:
            raise ValueError(f"Unexpected sweep name: {path.name}")
        year, month, day, hour, minute, second = match.groups()
        meta = path.with_suffix(".sigmf-meta")
        if not meta.is_file():
            raise FileNotFoundError(f"Missing metadata for {path.name}")
        if path.stat().st_size != DATA_BYTES or meta.stat().st_size <= DATA_BYTES:
            raise ValueError(f"{path.name} does not have the expected file sizes.")
        stamp = f"{year}-{month}-{day}T{hour}:{minute}:{second}"
        check_meta(meta, site, stamp)
        grouped[f"{year}{month}{day}"].append(path)
    for day, paths in grouped.items():
        paths.sort(key=lambda item: item.name)
        stamps = [item.name for item in paths]
        if len(set(stamps)) != len(stamps):
            raise ValueError(f"{site} {day} has duplicate sweep timestamps.")
    return dict(grouped)


def convert_day(
    site: str,
    day: str,
    paths: list[Path],
    freq_hz: np.ndarray,
    region: str,
) -> None:
    destination = OUTPUT / site / day
    if (destination / "dataset_info.json").is_file():
        print(f"skip {site}/{day}")
        return
    free = shutil.disk_usage(OUTPUT).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(
            f"Only {free / 1024**3:.1f} GiB free; stopping before {site}/{day}."
        )

    power = np.empty((len(paths), N_FREQ), dtype=np.float32)
    for index, path in enumerate(paths):
        sweep = np.fromfile(path, dtype="<f4")
        if sweep.shape != (N_FREQ,):
            raise ValueError(f"{path.name} has {sweep.size} bins, expected {N_FREQ}.")
        power[index] = sweep
    if not np.isfinite(power).all():
        raise ValueError(f"{site}/{day} contains non-finite power values.")
    if power.shape != (len(paths), N_FREQ):
        raise ValueError(f"{site}/{day} stacked shape is {power.shape}.")

    freq32 = np.ascontiguousarray(freq_hz, dtype=np.float32)
    if freq32.shape != (N_FREQ,) or not np.all(np.diff(freq32.astype(np.float64)) > 0):
        raise ValueError(f"{site} frequency axis is not increasing in float32 Hz.")

    info = {
        "source": "AERPAW",
        "site": site,
        "session": day,
        "band": "87.16-6019.18",
        "region": region,
        "filename": f"{paths[0].name}..{paths[-1].name}",
        "freq_start_mhz": float(freq_hz[0] / 1e6),
        "freq_end_mhz": float(freq_hz[-1] / 1e6),
        "bin_hz": None,
        "freq_axis": "measured",
        "n_time": int(power.shape[0]),
        "n_freq": int(power.shape[1]),
    }
    table = pa.table(
        {
            "targets": list_array_2d([power], np.float32),
            "frequency": list_array_1d([freq_hz], np.float32),
            "unit": pa.array(["dBm"]),
            "info": pa.array([info], type=INFO_TYPE),
        }
    )
    dataset = Dataset(table)
    temporary = OUTPUT / f".{site}-{day}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    dataset.save_to_disk(temporary)
    del dataset, table, power
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)
    print(
        f"{site}/{day}: ({info['n_time']}, {info['n_freq']}) "
        f"{info['freq_start_mhz']:.3f}-{info['freq_end_mhz']:.3f} MHz "
        f"-> {destination}"
    )


def region_of(folder: Path) -> str:
    meta = next(folder.glob("*.sigmf-meta"))
    with meta.open(encoding="utf-8") as handle:
        campaign = json.load(handle)["global"]["dataset:campaign"]
    if not isinstance(campaign, str) or not campaign:
        raise ValueError(f"{folder.name} has no campaign name.")
    return campaign


def archive_folder(folder: Path) -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    destination = ARCHIVE / folder.name
    if destination.exists():
        raise FileExistsError(f"Archive destination already exists: {destination}")
    print(f"moving {folder} -> {destination}")
    shutil.move(str(folder), str(destination))
    if folder.exists() or not (destination / next(destination.iterdir()).name).exists():
        raise RuntimeError(f"Move of {folder.name} did not finish cleanly.")
    print(f"archived {destination}")


def convert_group(folder_name: str, site: str) -> None:
    folder = SOURCE / folder_name
    archived = ARCHIVE / folder_name
    if not folder.is_dir():
        if archived.is_dir() and any((OUTPUT / site).glob("*/dataset_info.json")):
            print(f"{site} already archived at {archived}")
            return
        raise FileNotFoundError(f"Missing {folder}")

    freq_hz = read_frequency_hz(next(folder.glob("*.sigmf-meta")))
    # Every meta in a node has the same size, and sampled axes match. Re-read
    # one file from the other end and require the same centers.
    last_meta = sorted(folder.glob("*.sigmf-meta"))[-1]
    other = read_frequency_hz(last_meta)
    if not np.array_equal(freq_hz, other):
        raise ValueError(f"{site} frequency axis is not the same in every sweep.")
    region = region_of(folder)
    grouped = sweeps_by_day(folder, site)
    print(
        f"{site}: {sum(len(paths) for paths in grouped.values())} sweeps, {len(grouped)} days"
    )
    for day in sorted(grouped):
        convert_day(site, day, grouped[day], freq_hz, region)
    archive_folder(folder)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for folder_name, site in GROUPS:
        convert_group(folder_name, site)
    macosx = SOURCE / "__MACOSX"
    if macosx.is_dir():
        archive_folder(macosx)


if __name__ == "__main__":
    main()
