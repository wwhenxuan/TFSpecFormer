"""Convert LSM token sequences into Hugging Face spectrum datasets.

Each published row is one FFT bin. Its 256 spectrum tokens are one second of
PSD at that bin, quantized to integer dBm. Metadata around those tokens gives
the tuned center frequency, the bin index, the receiver gain, and the
timestamp. Rows that share a center frequency, gain, and timestamp are one
recording. They are stacked on the frequency axis after an fftshift, so
``targets`` has shape ``(time, frequency)`` and ``frequency`` increases.

The published ``input_ids`` are not the raw token row. They are the metadata,
the first 128 PSD tokens, a start token, and all but the last future PSD
token. The last PSD token is the final label.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from electrosense_to_hf import INFO_TYPE

SOURCE = Path("/data/wwx/TFSpecFormer/LSM_Tokenized_Full_raw/data")
OUTPUT = Path("/data/wwx/TFSpecFormer/LSM_Tokenized_Full")

# Tuned center frequencies, in Hz, keyed by the frequency token.
CENTER_HZ = np.array(
    [
        0,
        54e6,
        74e6,
        98e6,
        174e6,
        194e6,
        214e6,
        470e6,
        490e6,
        510e6,
        530e6,
        550e6,
        570e6,
        590e6,
        610e6,
        630e6,
        650e6,
        670e6,
        690e6,
        710e6,
        730e6,
        750e6,
        770e6,
        790e6,
        810e6,
        830e6,
        850e6,
        870e6,
        890e6,
        910e6,
        930e6,
        950e6,
        970e6,
        990e6,
    ],
    dtype=np.float64,
)
SAMPLE_RATE_HZ = 20_000_000.0
N_BINS = 256
N_TIME = 256
BIN_HZ = SAMPLE_RATE_HZ / N_BINS
HEADER = 36
# input_ids = metadata + first 128 PSD tokens + BOS + PSD tokens 128..254
BOS_AT = HEADER + N_TIME // 2


def read_tokens(path: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.ParquetFile(path).read(columns=["input_ids", "labels"])
    arrays = []
    for name in ("input_ids", "labels"):
        column = table.column(name).combine_chunks()
        offsets = column.offsets.to_numpy()
        if not np.all(np.diff(offsets) == HEADER + N_TIME):
            raise ValueError(f"{path.name} {name} rows are not length 292.")
        values = column.values.to_numpy()
        arrays.append(values.reshape(-1, HEADER + N_TIME))
    return arrays[0], arrays[1]


def psd_dbm(
    ids: np.ndarray, labels: np.ndarray, path: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(n, 256)`` integer dBm and the 36-token header."""
    if not np.all(ids[:, BOS_AT] == 126):
        raise ValueError(f"{path.name} is missing the spectrum start token.")
    if not np.all(labels[:, :BOS_AT] == -100):
        raise ValueError(f"{path.name} labels are not masked on the context.")
    if not np.array_equal(ids[:, BOS_AT + 1 :], labels[:, BOS_AT:-1]):
        raise ValueError(f"{path.name} future tokens do not match the labels.")
    header = ids[:, :HEADER]
    tags_ok = (
        (header[:, 0] == 124)
        & (header[:, 1] == 114)
        & (header[:, 3] == 115)
        & (header[:, 4] == 116)
        & (header[:, 7] == 117)
        & (header[:, 8] == 118)
        & (header[:, 10] == 119)
        & (header[:, 11] == 122)
        & (header[:, 13] == 123)
        & (header[:, 14] == 122)
        & (header[:, 16] == 123)
        & (header[:, 12] == header[:, 15])
        & (header[:, 17] == 102)
        & (header[:, 19] == 103)
        & (header[:, 20] == 104)
        & (header[:, 22] == 105)
        & (header[:, 23] == 106)
        & (header[:, 25] == 107)
        & (header[:, 26] == 108)
        & (header[:, 28] == 109)
        & (header[:, 29] == 110)
        & (header[:, 31] == 111)
        & (header[:, 32] == 112)
        & (header[:, 34] == 113)
        & (header[:, 35] == 125)
    )
    if not np.all(tags_ok):
        raise ValueError(f"{path.name} has a metadata tag out of place.")
    tokens = np.concatenate(
        [ids[:, HEADER:BOS_AT], labels[:, BOS_AT:].astype(np.int32, copy=False)],
        axis=1,
    )
    if tokens.shape[1] != N_TIME or tokens.min() < 1 or tokens.max() > 101:
        raise ValueError(f"{path.name} PSD tokens are outside 1–101.")
    # Token 1 is -118 dBm and token 101 is -18 dBm. Interior tokens are the
    # integer dBm plus 119. Values outside that span were clipped.
    return (tokens - 119).astype(np.float32), header


def recording_fields(header: np.ndarray) -> dict[str, np.ndarray]:
    freq_token = header[:, 2].astype(np.int16)
    bin_hi = header[:, 5].astype(np.int16) - 1
    bin_lo = header[:, 6].astype(np.int16) - 1
    fft_bin = bin_hi * 16 + bin_lo
    if (
        freq_token.min() < 1
        or freq_token.max() > 33
        or bin_hi.min() < 0
        or bin_hi.max() > 15
        or bin_lo.min() < 0
        or bin_lo.max() > 15
    ):
        raise ValueError("Frequency token or FFT bin is outside its range.")
    gain = header[:, 9].astype(np.int16) - 1
    month = header[:, 21].astype(np.int16)
    day = header[:, 18].astype(np.int16)
    year = header[:, 24].astype(np.int16) + 2015
    hour = header[:, 27].astype(np.int16) - 1
    minute = header[:, 30].astype(np.int16) - 1
    second = header[:, 33].astype(np.int16) - 1
    if (
        gain.min() < 0
        or gain.max() > 79
        or month.min() < 1
        or month.max() > 12
        or day.min() < 1
        or day.max() > 31
        or hour.min() < 0
        or hour.max() > 23
        or minute.min() < 0
        or minute.max() > 59
        or second.min() < 0
        or second.max() > 59
    ):
        raise ValueError("A metadata field is outside its physical range.")
    key = freq_token.astype(np.int64)
    for part, width in (
        (gain, 7),
        (year, 12),
        (month, 4),
        (day, 5),
        (hour, 5),
        (minute, 6),
        (second, 6),
    ):
        key = (key << width) | part.astype(np.int64)
    return {
        "key": key,
        "bin": fft_bin.astype(np.int16),
        "freq_token": freq_token,
        "gain": gain,
        "year": year,
        "month": month,
        "day": day,
        "hour": hour,
        "minute": minute,
        "second": second,
    }


def load_rows(source: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load every split. The published split assigns bins of one recording to
    different partitions, so a spectrum is complete only after they are pooled.
    """
    files = sorted(source.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {source}.")
    psd_parts = []
    field_parts: dict[str, list[np.ndarray]] = {}
    for index, path in enumerate(files, start=1):
        ids, labels = read_tokens(path)
        psd, header = psd_dbm(ids, labels, path)
        fields = recording_fields(header)
        psd_parts.append(psd)
        for name, values in fields.items():
            field_parts.setdefault(name, []).append(values)
        print(f"  [{index}/{len(files)}] {path.name}: {len(psd)} bins", flush=True)
        del ids, labels, psd, header
    stacked = {name: np.concatenate(parts) for name, parts in field_parts.items()}
    return np.concatenate(psd_parts), stacked


def assemble(psd: np.ndarray, fields: dict[str, np.ndarray]):
    """Stack bins from one recording into increasing-frequency columns."""
    shifted = (fields["bin"].astype(np.int16) + N_BINS // 2) % N_BINS
    order = np.lexsort((shifted, fields["key"]))
    key = fields["key"][order]
    shifted = shifted[order]
    psd = psd[order]
    for name in fields:
        fields[name] = fields[name][order]

    change = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate(([0], change))
    stops = np.concatenate((change, [len(key)]))
    n_groups = len(starts)
    values = np.empty(psd.size, dtype=np.float32)
    inner = np.empty(n_groups * N_TIME + 1, dtype=np.int64)
    inner[0] = 0
    freq_values = np.empty(len(key), dtype=np.float32)
    freq_offsets = np.zeros(n_groups + 1, dtype=np.int64)
    n_freq = np.empty(n_groups, dtype=np.int32)
    bin_hz = np.empty(n_groups, dtype=np.float64)
    freq_start = np.empty(n_groups, dtype=np.float64)
    freq_end = np.empty(n_groups, dtype=np.float64)
    sessions = []
    bands = []
    filenames = []
    cursor = 0
    freq_cursor = 0
    steps = np.arange(1, N_TIME + 1, dtype=np.int64)
    for group, (start, stop) in enumerate(zip(starts, stops)):
        cols = shifted[start:stop]
        if cols.size != np.unique(cols).size:
            raise ValueError("One recording has two rows for the same FFT bin.")
        width = int(stop - start)
        block = np.ascontiguousarray(psd[start:stop].T)
        flat = block.ravel()
        values[cursor : cursor + flat.size] = flat
        base = int(inner[group * N_TIME])
        inner[group * N_TIME + 1 : (group + 1) * N_TIME + 1] = base + steps * width
        center = CENTER_HZ[int(fields["freq_token"][start])]
        freq = center + (cols.astype(np.int64) - N_BINS // 2) * BIN_HZ
        if freq.size > 1 and not np.all(np.diff(freq) > 0):
            raise ValueError("Frequency columns are not increasing.")
        freq_values[freq_cursor : freq_cursor + width] = freq
        cursor += flat.size
        freq_cursor += width
        n_freq[group] = width
        freq_offsets[group + 1] = freq_cursor
        contiguous = width == 1 or bool(np.all(np.diff(cols) == 1))
        bin_hz[group] = BIN_HZ if contiguous else np.nan
        freq_start[group] = freq[0] / 1e6
        freq_end[group] = freq[-1] / 1e6
        year = int(fields["year"][start])
        month = int(fields["month"][start])
        day = int(fields["day"][start])
        hour = int(fields["hour"][start])
        minute = int(fields["minute"][start])
        second = int(fields["second"][start])
        gain = int(fields["gain"][start])
        session = f"{year:04d}{month:02d}{day:02d}T{hour:02d}{minute:02d}{second:02d}"
        band = str(int(center / 1e6))
        sessions.append(session)
        bands.append(band)
        filenames.append(f"{int(center)}Hz_g{gain}_{session}")
    if (
        cursor != values.size
        or freq_cursor != len(freq_values)
        or inner[-1] != values.size
    ):
        raise RuntimeError("Spectrum buffers were not filled.")
    info = pa.StructArray.from_arrays(
        [
            pa.array(["LSM"] * n_groups),
            pa.array(["NEXTT"] * n_groups),
            pa.array(sessions),
            pa.array(bands),
            pa.array(["sub-GHz"] * n_groups),
            pa.array(filenames),
            pa.array(freq_start),
            pa.array(freq_end),
            pa.array(bin_hz, mask=np.isnan(bin_hz)),
            pa.array(["measured"] * n_groups),
            pa.array(np.full(n_groups, N_TIME, dtype=np.int32)),
            pa.array(n_freq),
        ],
        fields=list(INFO_TYPE),
    )
    targets = pa.LargeListArray.from_arrays(
        pa.array(np.arange(n_groups + 1, dtype=np.int64) * N_TIME),
        pa.LargeListArray.from_arrays(
            pa.array(inner),
            pa.array(values, type=pa.float32()),
        ),
    )
    frequency = pa.LargeListArray.from_arrays(
        pa.array(freq_offsets),
        pa.array(freq_values, type=pa.float32()),
    )
    table = pa.table(
        {
            "targets": targets,
            "frequency": frequency,
            "unit": pa.array(["dBm"] * n_groups),
            "info": info,
        }
    )
    return table, n_freq


def convert_all(source: Path, output: Path) -> None:
    import shutil

    if (output / "dataset_info.json").is_file():
        print(f"skip {output}", flush=True)
        return
    psd, fields = load_rows(source)
    table, n_freq = assemble(psd, fields)
    del psd, fields
    temporary = output.parent / f".{output.name}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    Dataset(table).save_to_disk(temporary)
    del table
    # The bin-wise train/validation/test partitions are replaced by one
    # dataset of complete recordings.
    if output.exists():
        for child in output.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        output.mkdir(parents=True)
    for child in temporary.iterdir():
        child.rename(output / child.name)
    temporary.rmdir()
    print(
        f"{len(n_freq)} recordings, "
        f"bins/recording min={int(n_freq.min())} median={float(np.median(n_freq)):.0f} "
        f"max={int(n_freq.max())} -> {output}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    convert_all(args.source, args.output)


if __name__ == "__main__":
    main()
