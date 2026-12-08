"""Convert ElectroSense PSD arrays into Hugging Face datasets.

Each ``.npy`` file becomes one row. ``targets`` keeps the original ``(time, frequency)``
array. ``frequency`` is the center of each frequency column, in Hz. ``unit`` is ``dB``.
``info`` holds the site, session, band, and the frequency-axis decision.
Arrays are stored as float32. ``--merge-site`` puts every date of one site into a
single dataset without joining the spectra into one array.
"""

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from datasets import Dataset

# ElectroSense uses 215 FFT bins across each 2 MHz hop. Labeled band edges in the
# filenames fall on the first and last bin, so the spacing is 2 MHz / 215.
NOMINAL_BIN_HZ = 2e6 / 215
SWEEP_HIGH_MHZ = 1766.0
MATCH_TOLERANCE = 0.02

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "ElectroSense"
OUTPUT = ROOT / "data" / "ElectroSense_hf"

BAND_PATTERN = re.compile(
    r"SpectrumBands_(\d+)_(\d+)_([A-Za-z0-9]+)_([A-Za-z0-9]+)_(\d+)_(\d+)"
)
BAND_PATTERN_NO_REGION = re.compile(
    r"SpectrumBands_(\d+)_(\d+)_([A-Za-z0-9]+)_(\d+)_(\d+)"
)

INFO_TYPE = pa.struct(
    [
        ("source", pa.string()),
        ("site", pa.string()),
        ("session", pa.string()),
        ("band", pa.string()),
        ("region", pa.string()),
        ("filename", pa.string()),
        ("freq_start_mhz", pa.float64()),
        ("freq_end_mhz", pa.float64()),
        ("bin_hz", pa.float64()),
        ("freq_axis", pa.string()),
        ("n_time", pa.int32()),
        ("n_freq", pa.int32()),
    ]
)


def parse_filename(name: str) -> tuple[str, str, list[tuple[float, float]]]:
    """Return the band, region, and every plausible ``(start_mhz, end_mhz)`` pair."""
    match = BAND_PATTERN.search(name)
    if match:
        start, end, band, region, start_b, end_b = match.groups()
        raw_pairs = [(int(start), int(end)), (int(start_b), int(end_b))]
    else:
        match = BAND_PATTERN_NO_REGION.search(name)
        if match is None:
            raise ValueError(f"Cannot parse frequency bounds from {name}")
        start, end, band, start_b, end_b = match.groups()
        region = ""
        raw_pairs = [(int(start), int(end)), (int(start_b), int(end_b))]

    spans = []
    seen = set()
    for left, right in raw_pairs:
        left_opts = [float(left)]
        right_opts = [float(right)]
        if left >= 1000:
            left_opts.append(left / 10)
        if right >= 1000:
            right_opts.append(right / 10)
        for start_mhz in left_opts:
            for end_mhz in right_opts:
                if end_mhz <= start_mhz:
                    continue
                if not (20 <= start_mhz <= 2000 and 20 < end_mhz <= 4000):
                    continue
                key = (round(start_mhz, 4), round(end_mhz, 4))
                if key in seen:
                    continue
                seen.add(key)
                spans.append((start_mhz, end_mhz))
    return band.lower(), region, spans


def select_axis(
    n_freq: int, spans: list[tuple[float, float]]
) -> tuple[float, float, str] | None:
    """Choose the frequency edges stored in ``info`` and how the axis was built."""
    if not spans:
        return None
    if n_freq <= 1:
        start_mhz, end_mhz = min(spans, key=lambda span: span[1] - span[0])
        return start_mhz, end_mhz, "empty"

    scored = []
    for start_mhz, end_mhz in spans:
        bin_hz = (end_mhz - start_mhz) * 1e6 / (n_freq - 1)
        rel = abs(bin_hz - NOMINAL_BIN_HZ) / NOMINAL_BIN_HZ
        scored.append((rel, start_mhz, end_mhz))
    scored.sort()
    rel, start_mhz, end_mhz = scored[0]
    if rel <= MATCH_TOLERANCE:
        return start_mhz, end_mhz, "labeled_edges"

    narrow = min(spans, key=lambda span: span[1] - span[0])
    expected = (narrow[1] - narrow[0]) * 1e6 / NOMINAL_BIN_HZ
    if expected < 0.25 * n_freq:
        anchored = []
        for start_mhz in sorted({edge for span in spans for edge in span}):
            end_mhz = start_mhz + (n_freq - 1) * NOMINAL_BIN_HZ / 1e6
            if abs(end_mhz - SWEEP_HIGH_MHZ) <= 5:
                anchored.append((start_mhz, end_mhz))
        if anchored:
            start_mhz, end_mhz = min(
                anchored, key=lambda span: abs(span[1] - SWEEP_HIGH_MHZ)
            )
            return start_mhz, end_mhz, "nominal_spacing"

    return start_mhz, end_mhz, "labeled_edges"


def frequency_axis(
    n_freq: int, start_mhz: float, end_mhz: float, kind: str
) -> np.ndarray:
    if n_freq <= 0 or kind == "empty":
        return np.zeros(0, dtype=np.float64)
    if kind == "nominal_spacing":
        return start_mhz * 1e6 + np.arange(n_freq, dtype=np.float64) * NOMINAL_BIN_HZ
    if n_freq == 1:
        return np.array([start_mhz * 1e6], dtype=np.float64)
    return np.linspace(start_mhz * 1e6, end_mhz * 1e6, n_freq, dtype=np.float64)


def list_array_2d(arrays: list[np.ndarray], dtype: np.dtype) -> pa.LargeListArray:
    """Column of variable-shape ``(time, frequency)`` arrays."""
    arrow_type = pa.from_numpy_dtype(dtype)
    chunks = []
    inner_offsets = [0]
    outer_offsets = [0]
    for array in arrays:
        array = np.ascontiguousarray(array, dtype=dtype)
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D spectrum, found shape {array.shape}.")
        n_time, n_freq = array.shape
        if array.size:
            chunks.append(array.ravel())
        if n_time:
            base = inner_offsets[-1]
            step = np.arange(n_time, dtype=np.int64) + 1
            inner_offsets.extend((base + step * n_freq).tolist())
        outer_offsets.append(outer_offsets[-1] + n_time)
    values = (
        pa.array(np.concatenate(chunks), type=arrow_type)
        if chunks
        else pa.array([], type=arrow_type)
    )
    inner = pa.LargeListArray.from_arrays(
        pa.array(inner_offsets, type=pa.int64()), values
    )
    return pa.LargeListArray.from_arrays(
        pa.array(outer_offsets, type=pa.int64()), inner
    )


def list_array_1d(arrays: list[np.ndarray], dtype: np.dtype) -> pa.LargeListArray:
    arrow_type = pa.from_numpy_dtype(dtype)
    chunks = [np.ascontiguousarray(array, dtype=dtype).ravel() for array in arrays]
    offsets = [0]
    for array in chunks:
        offsets.append(offsets[-1] + array.size)
    values = (
        pa.array(np.concatenate(chunks), type=arrow_type)
        if any(array.size for array in chunks)
        else pa.array([], type=arrow_type)
    )
    return pa.LargeListArray.from_arrays(pa.array(offsets, type=pa.int64()), values)


def convert_rows(rows: list[tuple[str, str, Path]], dtype: np.dtype) -> Dataset:
    """One row per spectrum file. ``rows`` are ``(site, session, path)``."""
    targets = []
    frequencies = []
    infos = []
    for site, session, path in rows:
        spectrum = np.load(path)
        if spectrum.ndim != 2:
            raise ValueError(f"{path} has shape {spectrum.shape}, expected 2D.")
        n_time, n_freq = spectrum.shape
        band, region, spans = parse_filename(path.name)
        selected = select_axis(n_freq, spans)
        if selected is None:
            raise ValueError(f"No frequency span parsed from {path.name}.")
        start_mhz, end_mhz, kind = selected
        axis = frequency_axis(n_freq, start_mhz, end_mhz, kind)
        if axis.shape != (n_freq,):
            raise ValueError(
                f"Frequency axis for {path.name} does not match {n_freq} bins."
            )
        targets.append(spectrum)
        frequencies.append(axis)
        infos.append(
            {
                "source": "ElectroSense",
                "site": site,
                "session": session,
                "band": band,
                "region": region,
                "filename": path.name,
                "freq_start_mhz": start_mhz,
                "freq_end_mhz": end_mhz,
                "bin_hz": (
                    None if n_freq < 2 else float((axis[-1] - axis[0]) / (n_freq - 1))
                ),
                "freq_axis": kind,
                "n_time": int(n_time),
                "n_freq": int(n_freq),
            }
        )

    table = pa.table(
        {
            "targets": list_array_2d(targets, dtype),
            "frequency": list_array_1d(frequencies, dtype),
            "unit": pa.array(["dB"] * len(rows)),
            "info": pa.array(infos, type=INFO_TYPE),
        }
    )
    return Dataset(table)


def convert_group(
    site: str, session: str, paths: list[Path], dtype: np.dtype
) -> Dataset:
    ordered = sorted(paths, key=lambda item: item.name)
    return convert_rows([(site, session, path) for path in ordered], dtype)


def site_sessions(source: Path) -> dict[tuple[str, str], list[Path]]:
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in sorted(source.rglob("*.npy")):
        session = path.parent.name
        site = path.parent.parent.name
        groups.setdefault((site, session), []).append(path)
    return groups


def save_merged_site(site: str, dtype: np.dtype = np.float32) -> Path:
    """Write every date of one site into a single dataset, one spectrum per row."""
    grouped = [
        (session, paths)
        for (name, session), paths in sorted(site_sessions(SOURCE).items())
        if name == site
    ]
    if not grouped:
        raise FileNotFoundError(f"No ElectroSense arrays found for {site}.")
    rows = [
        (site, session, path)
        for session, paths in grouped
        for path in sorted(paths, key=lambda item: item.name)
    ]
    dataset = convert_rows(rows, dtype)
    destination = OUTPUT / site
    temporary = OUTPUT / f".{site}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    dataset.save_to_disk(temporary)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)
    sessions = ", ".join(session for session, _ in grouped)
    print(f"{site}: {len(dataset)} rows from {sessions} -> {destination}")
    return destination


def save_madrid(dtype: np.dtype = np.float32) -> Path:
    """Save the three Madrid spectra as separate rows of one dataset."""
    files = ["spec4_data.csv", "spec25_data.csv", "spec151_data.csv"]
    targets = []
    frequencies = []
    infos = []
    for name in files:
        frame = pd.read_csv(ROOT / "data" / name)
        stamps = pd.to_datetime(frame["timestamp"])
        values = frame.drop(columns=["timestamp"]).to_numpy(dtype=np.float64)
        freq_mhz = np.array(
            [float(column) for column in frame.columns[1:]], dtype=np.float64
        )
        spacing = np.diff(freq_mhz)
        uniform = spacing.size > 0 and np.allclose(spacing, spacing[0])
        targets.append(values)
        frequencies.append(freq_mhz * 1e6)
        infos.append(
            {
                "source": "Madrid",
                "site": "Madrid",
                "session": f"{stamps.iloc[0]:%Y-%m-%d}_{stamps.iloc[-1]:%Y-%m-%d}",
                "band": "",
                "region": "Madrid",
                "filename": name,
                "freq_start_mhz": float(freq_mhz[0]),
                "freq_end_mhz": float(freq_mhz[-1]),
                "bin_hz": float(spacing[0] * 1e6) if uniform else None,
                "freq_axis": "column_labels",
                "n_time": int(values.shape[0]),
                "n_freq": int(values.shape[1]),
            }
        )
    dataset = Dataset(
        pa.table(
            {
                "targets": list_array_2d(targets, dtype),
                "frequency": list_array_1d(frequencies, dtype),
                "unit": pa.array(["unspecified"] * len(files)),
                "info": pa.array(infos, type=INFO_TYPE),
            }
        )
    )
    destination = OUTPUT / "Madrid"
    temporary = OUTPUT / ".Madrid.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(temporary)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)
    print(f"Madrid: {len(dataset)} rows -> {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ElectroSense PSD arrays.")
    parser.add_argument(
        "--merge-site",
        help="Write every date of this site as separate rows of one float32 dataset.",
    )
    parser.add_argument(
        "--madrid",
        action="store_true",
        help="Write data/spec4, spec25, and spec151 as data/ElectroSense_hf/Madrid.",
    )
    args = parser.parse_args()
    if args.madrid:
        save_madrid(np.float32)
        return
    if args.merge_site:
        save_merged_site(args.merge_site, np.float32)
        return

    groups = site_sessions(SOURCE)
    if not groups:
        raise FileNotFoundError(f"No ElectroSense arrays found in {SOURCE}.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for index, ((site, session), paths) in enumerate(sorted(groups.items()), start=1):
        if (OUTPUT / site / "dataset_info.json").is_file():
            print(
                f"[{index}/{len(groups)}] {site}/{session}: skip, {site} is already one dataset"
            )
            continue
        dataset = convert_group(site, session, paths, np.float32)
        destination = OUTPUT / site / session
        dataset.save_to_disk(destination)
        print(
            f"[{index}/{len(groups)}] {site}/{session}: {len(dataset)} rows -> {destination}"
        )


if __name__ == "__main__":
    main()
