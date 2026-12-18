import math
import os
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset
from tqdm import tqdm

from tfsformer.configuration import (
    MASK_MODES,
    DatasetMode,
    TFSpecFormerForecastingConfig,
    TFSpecFormerTrainingConfig,
)
from tfsformer.utils import as_series, left_pad_and_cat

TASK_IDS = {"random": 0, "time": 1, "frequency": 2}
MIN_FREQUENCY_CHANNELS = 8
MAX_TIME_MASK_TOKENS = 16


def find_dataset_dirs(path: str) -> list[str]:
    """Return every saved dataset under ``path``, including ``path`` itself."""
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return []
    markers = ("dataset_info.json", "dataset_dict.json")
    if any(os.path.isfile(os.path.join(path, name)) for name in markers):
        return [path]
    found = []
    for dirpath, dirnames, filenames in os.walk(path):
        if any(name in filenames for name in markers):
            found.append(dirpath)
            dirnames[:] = []
    return sorted(found)


def open_dataset(path: str):
    """Load one Hugging Face dataset directory."""
    from datasets import DatasetDict, load_from_disk

    loaded = load_from_disk(path)
    if isinstance(loaded, DatasetDict):
        split = "train" if "train" in loaded else next(iter(loaded))
        loaded = loaded[split]
    return loaded


def _mapping(value) -> dict | None:
    if value is None or isinstance(value, (str, bytes, int, float)):
        return None
    if isinstance(value, dict):
        return value
    try:
        return dict(value)
    except (TypeError, ValueError):
        return None


def orient_spectrum(array: np.ndarray, info=None) -> np.ndarray:
    """Return a contiguous ``(frequency, time)`` array.

    ElectroSense stores ``targets`` as ``(time, frequency)``. ``info.n_time`` and
    ``info.n_freq`` select the axis when they are present.
    """
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 1:
        return np.ascontiguousarray(array.reshape(1, -1))
    if array.ndim != 2:
        raise ValueError(
            f"A spectrum must have shape (T, F) or (F, T), found {array.shape}."
        )
    meta = _mapping(info)
    if meta is not None and "n_time" in meta and "n_freq" in meta:
        n_time, n_freq = int(meta["n_time"]), int(meta["n_freq"])
        if array.shape == (n_time, n_freq):
            return np.ascontiguousarray(array.T)
        if array.shape == (n_freq, n_time):
            return np.ascontiguousarray(array)
    return np.ascontiguousarray(array.T)


def series_from_record(record) -> torch.Tensor:
    """Read one spectrum as float32 ``(frequency, time)`` or one series as ``(C, T)``."""
    if isinstance(record, torch.Tensor):
        return as_series(record)
    if isinstance(record, np.ndarray):
        return as_series(record)
    if not isinstance(record, dict):
        return as_series(record)
    if "targets" in record and record["targets"] is not None:
        return torch.from_numpy(orient_spectrum(record["targets"], record.get("info")))
    if "target" in record and record["target"] is not None:
        return as_series(record["target"])
    raise ValueError("Record has neither 'targets' nor 'target'.")


def _row_dict(row, columns: Sequence[str]) -> dict:
    data = {}
    for column in columns:
        try:
            data[column] = row[column]
        except (KeyError, IndexError, TypeError):
            continue
    return data


def shard_directories(path: str) -> list[str]:
    """Numeric child datasets, ordered by shard index. ``train/0`` then ``train/1``."""
    if not path or not os.path.isdir(path):
        return []
    shards = []
    for name in os.listdir(path):
        if not name.isdigit():
            continue
        directory = os.path.join(path, name)
        marker = os.path.join(directory, "dataset_info.json")
        if os.path.isdir(directory) and os.path.isfile(marker):
            shards.append(directory)
    return sorted(shards, key=lambda directory: int(os.path.basename(directory)))


def training_sources(paths: str | Sequence[str], process_index: int) -> list[str]:
    """Pick this process's dataset. Numbered shards are split one process per shard."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [os.fspath(paths)]
    chosen = []
    for path in paths:
        if not path or not os.path.isdir(path):
            continue
        shards = shard_directories(path)
        if shards:
            chosen.append(shards[int(process_index) % len(shards)])
            continue
        chosen.extend(find_dataset_dirs(path))
    return chosen


def _arrow_table(dataset):
    data = dataset.data
    return data.table if hasattr(data, "table") else data


def _logical_offsets(array, count: int) -> np.ndarray:
    offsets = array.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if len(offsets) == count + 1:
        return offsets
    base = int(getattr(array, "offset", 0))
    return offsets[base : base + count + 1]


def _primitive_buffer(array) -> np.ndarray:
    """Float values of one list array. Zero-copy when the chunk is contiguous."""
    import pyarrow as pa

    values = array.values
    if int(getattr(array, "offset", 0)) == 0 and int(getattr(values, "offset", 0)) == 0:
        try:
            return values.to_numpy(zero_copy_only=True)
        except (pa.ArrowInvalid, ValueError):
            return values.to_numpy(zero_copy_only=False)
    return np.asarray(array.flatten().to_numpy(zero_copy_only=False))


def _rectangular_rows(
    offsets: np.ndarray, inner_offsets: np.ndarray, nulls: np.ndarray
):
    """Rows whose inner lists share one positive width."""
    starts = offsets[:-1]
    ends = offsets[1:]
    counts = ends - starts
    widths = np.diff(inner_offsets)
    if len(widths) == 0:
        empty = np.zeros(len(counts), dtype=bool)
        zeros = np.zeros(len(counts), dtype=np.int64)
        return empty, counts, zeros, zeros, zeros
    changes = np.zeros(len(widths), dtype=np.int32)
    if len(widths) > 1:
        changes[1:] = np.cumsum(widths[1:] != widths[:-1])
    last = np.clip(ends - 1, 0, max(len(widths) - 1, 0))
    first = np.clip(starts, 0, max(len(widths) - 1, 0))
    uniform = changes[last] == changes[first]
    width = np.zeros(len(counts), dtype=np.int64)
    usable = counts > 0
    width[usable] = widths[first[usable]]
    value_start = inner_offsets[starts]
    value_end = inner_offsets[ends]
    span = value_end - value_start
    valid = (~nulls) & usable & (width > 0) & uniform & (span == width * counts)
    return valid, counts, width, value_start, value_end


def _matrix_tensor(
    flat: np.ndarray, start: int, end: int, rows: int, cols: int, transpose: bool
):
    """Copy one matrix once, into ``(F, T)`` when ``transpose`` is set."""
    src = np.reshape(flat[start:end], (rows, cols))
    if not transpose:
        out = np.empty((rows, cols), dtype=np.float32)
        np.copyto(out, src)
        return torch.from_numpy(out)
    out = np.empty((cols, rows), dtype=np.float32)
    # A tiled transpose keeps each read inside cache. One bulk transpose does not.
    tile = 64
    if rows < tile or cols < tile:
        np.copyto(out, src.T)
        return torch.from_numpy(out)
    for offset in range(0, rows, tile):
        block = src[offset : offset + tile]
        out[:, offset : offset + tile] = block.T
    return torch.from_numpy(out)


def _store_nested_chunk(
    chunk, rows: list, cursor: int, n_time: np.ndarray, n_freq: np.ndarray
) -> None:
    count = len(chunk)
    if count == 0:
        return
    nulls = chunk.is_null().to_numpy(zero_copy_only=False)
    offsets = _logical_offsets(chunk, count)
    child = chunk.values
    inner_offsets = _logical_offsets(child, len(child))
    flat = _primitive_buffer(child)
    valid, counts, width, value_start, value_end = _rectangular_rows(
        offsets, inner_offsets, nulls
    )
    for local in np.flatnonzero(valid):
        index = cursor + int(local)
        rows_n = int(counts[local])
        cols = int(width[local])
        time_n = int(n_time[index])
        freq_n = int(n_freq[index])
        already = time_n == cols and freq_n == rows_n
        transpose = not already
        rows[index] = _matrix_tensor(
            flat,
            int(value_start[local]),
            int(value_end[local]),
            rows_n,
            cols,
            transpose,
        )


def _column_is_nested(column) -> bool:
    import pyarrow as pa

    for chunk in column.chunks:
        if len(chunk) == 0:
            continue
        child = chunk.values
        return bool(pa.types.is_list(child.type) or pa.types.is_large_list(child.type))
    return False


def _store_flat_chunk(chunk, rows: list, cursor: int) -> None:
    count = len(chunk)
    if count == 0:
        return
    nulls = chunk.is_null().to_numpy(zero_copy_only=False)
    offsets = _logical_offsets(chunk, count)
    flat = _primitive_buffer(chunk)
    for local in range(count):
        index = cursor + local
        if rows[index] is not None or nulls[local]:
            continue
        start = int(offsets[local])
        end = int(offsets[local + 1])
        if end <= start:
            continue
        out = np.empty((1, end - start), dtype=np.float32)
        out[0] = flat[start:end]
        rows[index] = torch.from_numpy(out)


def _info_axes(column, count: int) -> tuple[np.ndarray, np.ndarray]:
    n_time = np.full(count, -1, dtype=np.int64)
    n_freq = np.full(count, -1, dtype=np.int64)
    if column is None:
        return n_time, n_freq
    cursor = 0
    for chunk in column.chunks:
        size = len(chunk)
        if size and chunk.null_count < size:
            nulls = (
                chunk.is_null().to_numpy(zero_copy_only=False)
                if chunk.null_count
                else None
            )
            for name, dest in (("n_time", n_time), ("n_freq", n_freq)):
                values = chunk.field(name).fill_null(-1).to_numpy(zero_copy_only=False)
                values = np.asarray(values, dtype=np.int64)
                if nulls is not None:
                    values = values.copy()
                    values[nulls] = -1
                dest[cursor : cursor + size] = values
        cursor += size
    return n_time, n_freq


class LoadedSpectra:
    """One process's spectra, decoded into memory before training starts."""

    def __init__(self, path: str, rows: list[torch.Tensor]) -> None:
        self.path = path
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.rows[index]


def _load_shard_rows(path: str, process_index: int = 0) -> list[torch.Tensor]:
    """Decode every usable row of one dataset into an owned float32 tensor."""
    import gc

    import pyarrow as pa

    dataset = open_dataset(path)
    table = _arrow_table(dataset)
    names = set(table.column_names)
    if "targets" not in names and "target" not in names:
        raise ValueError(f"{path} has neither 'targets' nor 'target'.")
    count = table.num_rows
    n_time, n_freq = _info_axes(
        table.column("info") if "info" in names else None, count
    )
    rows: list[torch.Tensor | None] = [None] * count
    stages = [name for name in ("targets", "target") if name in names]
    progress = tqdm(
        total=count * len(stages),
        position=process_index,
        desc=f"process {process_index} {os.path.basename(path)}",
        unit="row",
        leave=True,
        dynamic_ncols=True,
        mininterval=0.2,
    )
    try:
        if "targets" in names:
            column = table.column("targets")
            cursor = 0
            chunks = column.num_chunks
            nested = _column_is_nested(column)
            for chunk_index, chunk in enumerate(column.chunks):
                progress.set_postfix_str(f"targets {chunk_index + 1}/{chunks}")
                if nested:
                    _store_nested_chunk(chunk, rows, cursor, n_time, n_freq)
                else:
                    _store_flat_chunk(chunk, rows, cursor)
                cursor += len(chunk)
                progress.update(len(chunk))
        if "target" in names:
            column = table.column("target")
            cursor = 0
            chunks = column.num_chunks
            for chunk_index, chunk in enumerate(column.chunks):
                progress.set_postfix_str(f"target {chunk_index + 1}/{chunks}")
                _store_flat_chunk(chunk, rows, cursor)
                cursor += len(chunk)
                progress.update(len(chunk))
    finally:
        progress.close()
    loaded = [row for row in rows if row is not None]
    del dataset, table, rows
    gc.collect()
    pa.default_memory_pool().release_unused()
    return loaded


def open_training_spectra(paths: str | Sequence[str], process_index: int = 0):
    """Load only the shard assigned to ``process_index`` into memory.

    A directory of ``0``, ``1``, ``2``, ... is split across processes. Each
    process decodes its own shard once, then sampling indexes tensors.
    """
    sources = training_sources(paths, process_index)
    if not sources:
        raise FileNotFoundError(f"No training spectra found in {paths}.")
    rows: list[torch.Tensor] = []
    loaded_paths = []
    for path in sources:
        absolute = os.path.abspath(path)
        rows.extend(_load_shard_rows(absolute, process_index))
        loaded_paths.append(absolute)
    return LoadedSpectra(",".join(loaded_paths), rows)


def load_spectra(paths: Sequence[str]) -> list[torch.Tensor]:
    """Load every ``targets`` or ``target`` row under ``paths`` into memory.

    Missing directories and datasets without a spectrum column are skipped.
    ``targets`` are transposed to ``(F, T)``. ``target`` stays ``(T,)`` or ``(C, T)``.
    """
    spectra = []
    for path in paths:
        if not path or not os.path.isdir(path):
            continue
        for directory in find_dataset_dirs(path):
            loaded = open_dataset(directory)
            columns = [
                name
                for name in ("targets", "target", "info")
                if name in getattr(loaded, "column_names", [])
            ]
            if "targets" not in columns and "target" not in columns:
                continue
            for row in loaded:
                spectra.append(series_from_record(_row_dict(row, columns)))
    return spectra


def _order_key(row: dict, index: int):
    ident = row.get("id")
    if ident is None:
        return (index,)
    suffix = str(ident).rsplit("_", 1)[-1]
    if suffix.isdigit():
        return (int(suffix),)
    return (index,)


def _dataset_name(path: str, rows: Sequence[dict]) -> str:
    names = {
        row["dataset"]
        for row in rows
        if isinstance(row.get("dataset"), str) and row["dataset"]
    }
    if len(names) == 1:
        return next(iter(names))
    return os.path.basename(os.path.abspath(path))


def stack_dataset(path: str) -> tuple[str, torch.Tensor]:
    """Stack the equal-length rows of one dataset into a single ``(F, T)`` spectrum."""
    loaded = open_dataset(path)
    columns = [
        name
        for name in ("targets", "target", "info", "id", "dataset")
        if name in getattr(loaded, "column_names", [])
    ]
    if "targets" not in columns and "target" not in columns:
        raise ValueError(f"{path} has neither 'targets' nor 'target'.")
    rows = [_row_dict(row, columns) for row in loaded]
    enumerated = list(enumerate(rows))
    enumerated.sort(key=lambda item: (_order_key(item[1], item[0]), item[0]))
    series = [series_from_record(row) for _, row in enumerated]
    lengths = {int(item.shape[-1]) for item in series}
    if len(lengths) != 1:
        raise ValueError(f"{path} rows do not share one length: {sorted(lengths)}.")
    return _dataset_name(path, rows), torch.cat(series, dim=0)


def load_named_spectra(paths: str | Sequence[str]) -> list[tuple[str, torch.Tensor]]:
    """Load each dataset directory as one named, id-stacked spectrum."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [os.fspath(paths)]
    named = []
    used = set()
    for path in paths:
        if not path or not os.path.isdir(path):
            continue
        for directory in find_dataset_dirs(path):
            name, spectrum = stack_dataset(directory)
            if name in used:
                name = f"{name}-{os.path.basename(directory)}"
            used.add(name)
            named.append((name, spectrum))
    return named


def coerce_named_spectra(inputs) -> list[tuple[str, torch.Tensor]]:
    """Accept a directory, a list of records, or ``(name, series)`` pairs."""
    if isinstance(inputs, (str, os.PathLike)):
        return load_named_spectra(inputs)
    if isinstance(inputs, (torch.Tensor, np.ndarray)):
        return [("series", series_from_record(inputs))]
    if isinstance(inputs, dict):
        label = inputs.get("dataset") or inputs.get("id") or "series"
        return [(str(label), series_from_record(inputs))]
    if isinstance(inputs, tuple) and len(inputs) == 2 and isinstance(inputs[0], str):
        return [(inputs[0], series_from_record(inputs[1]))]
    named = []
    for index, item in enumerate(inputs):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            named.append((item[0], series_from_record(item[1])))
            continue
        if isinstance(item, dict):
            label = item.get("dataset") or item.get("id") or f"series-{index}"
            named.append((str(label), series_from_record(item)))
            continue
        named.append((f"series-{index}", series_from_record(item)))
    return named


def take_contiguous(series: torch.Tensor, max_rows: int, rng: np.random.Generator):
    """Slice a random contiguous block of frequency bins, preserving their order."""
    channels = int(series.shape[0])
    width = int(rng.integers(1, min(channels, max_rows) + 1))
    start = int(rng.integers(0, channels - width + 1))
    return series[start : start + width]


def resolve_mask_mode(
    mode: str, channels: int, rng: np.random.Generator, probs: dict[str, float]
) -> str:
    """Frequency masks need at least eight channels; otherwise redraw random or time."""
    if mode == "frequency" and channels < MIN_FREQUENCY_CHANNELS:
        keys = ["random", "time"]
        weights = np.array([probs[key] for key in keys], dtype=np.float64)
        weights = weights / weights.sum()
        return str(rng.choice(keys, p=weights))
    return mode


def random_hidden(
    channels: int,
    patches: int,
    ratio_min: float,
    ratio_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Hide a random fraction of tokens on each channel.

    Every channel draws its own ratio from ``[ratio_min, ratio_max]``. The hidden
    positions differ as well. At least one token stays visible when the channel
    has more than one token.
    """
    hidden = np.zeros((channels, patches), dtype=bool)
    for row in range(channels):
        if ratio_max <= ratio_min:
            ratio = float(ratio_min)
        else:
            ratio = float(rng.uniform(ratio_min, ratio_max))
        n_hide = int(round(ratio * patches))
        if patches > 1:
            n_hide = min(max(n_hide, 0), patches - 1)
        else:
            n_hide = 1 if ratio > 0 else 0
        if n_hide <= 0:
            continue
        picks = rng.choice(patches, size=n_hide, replace=False)
        hidden[row, picks] = True
    return hidden


def time_hidden(
    channels: int, patches: int, horizon: int, rng: np.random.Generator
) -> np.ndarray:
    """Hide a shared future suffix. At most 25% of channels may stay visible there.

    Those covariate channels keep the future unmasked and then receive an extra
    random mask covering 0% to 25% of their tokens.
    """
    hidden = np.zeros((channels, patches), dtype=bool)
    hidden[:, -horizon:] = True
    max_cov = int(math.floor(channels * 0.25))
    if channels <= 1 or max_cov < 1:
        return hidden
    n_cov = int(rng.integers(0, max_cov + 1))
    if n_cov == 0:
        return hidden
    chosen = np.atleast_1d(rng.choice(channels, size=n_cov, replace=False))
    for index in chosen:
        hidden[index] = False
        n_hide = int(round(float(rng.uniform(0.0, 0.25)) * patches))
        if n_hide <= 0:
            continue
        picks = rng.choice(patches, size=min(n_hide, patches), replace=False)
        hidden[index, picks] = True
    return hidden


def frequency_hidden(
    channels: int, patches: int, ratio: float, rng: np.random.Generator
) -> np.ndarray:
    """Hide every token of about ``ratio`` of the channels, leaving at least one."""
    if channels < 2:
        raise ValueError("A frequency mask needs at least two channels.")
    n_hide = int(round(ratio * channels))
    n_hide = min(max(n_hide, 1), channels - 1)
    hidden = np.zeros((channels, patches), dtype=bool)
    picks = rng.choice(channels, size=n_hide, replace=False)
    hidden[picks] = True
    return hidden


def visible_from_hidden(hidden: np.ndarray, patch_size: int) -> torch.Tensor:
    visible = ~np.repeat(hidden, patch_size, axis=1)
    return torch.from_numpy(np.ascontiguousarray(visible.astype(np.float32)))


def sample_masked_window(
    series: torch.Tensor,
    mode: str,
    rng: np.random.Generator,
    forecasting: TFSpecFormerForecastingConfig,
    training: TFSpecFormerTrainingConfig,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Cut one random patch-aligned window and build its visibility mask."""
    channels, length = series.shape
    patch = forecasting.input_patch_size
    min_patches = max(1, math.ceil(forecasting.min_past / patch))
    max_context = forecasting.context_length // patch
    max_horizon = min(MAX_TIME_MASK_TOKENS, forecasting.max_output_patches)

    if mode == "time":
        max_hist = min(max_context, length // patch - 1)
        if max_hist < min_patches:
            return None
        hist = int(rng.integers(min_patches, max_hist + 1))
        upper = min(
            max_horizon,
            length // patch - hist,
            int(math.floor(hist * 2 / 3)),
        )
        if upper < 1:
            return None
        horizon = int(rng.integers(1, upper + 1))
        total_patches = hist + horizon
        hidden = time_hidden(channels, total_patches, horizon, rng)
    else:
        max_patches = min(max_context, length // patch)
        if max_patches < min_patches:
            return None
        total_patches = int(rng.integers(min_patches, max_patches + 1))
        if mode == "random":
            hidden = random_hidden(
                channels,
                total_patches,
                training.mask_ratio_min,
                training.mask_ratio_max,
                rng,
            )
        elif mode == "frequency":
            hidden = frequency_hidden(channels, total_patches, 0.25, rng)
        else:
            raise ValueError(f"Unknown mask mode {mode!r}.")

    total = total_patches * patch
    start = int(rng.integers(0, length - total + 1))
    window = series[:, start : start + total].clone()
    return window, visible_from_hidden(hidden, patch)


def pack_groups(
    groups: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    task: str | None = None,
    dataset: str | None = None,
    dataset_index: int | None = None,
    context_length: int | None = None,
) -> dict:
    values = [item[0] for item in groups]
    masks = [item[1] for item in groups]
    group_ids = [
        torch.full((item[0].shape[0],), index, dtype=torch.long)
        for index, item in enumerate(groups)
    ]
    batch = {
        "values": left_pad_and_cat(values, float("nan")),
        "input_mask": left_pad_and_cat(masks, 0.0),
        "group_ids": torch.cat(group_ids, dim=0),
    }
    rows = batch["values"].shape[0]
    if task is not None:
        batch["task"] = task
        batch["task_id"] = torch.full((rows,), TASK_IDS[task], dtype=torch.long)
    if dataset is not None:
        batch["dataset"] = dataset
    if dataset_index is not None:
        batch["dataset_id"] = torch.full((rows,), dataset_index, dtype=torch.long)
    if context_length is not None:
        batch["context_length"] = torch.full(
            (rows,), int(context_length), dtype=torch.long
        )
    return batch


def _chunk_rows(values: torch.Tensor, mask: torch.Tensor, limit: int):
    if values.shape[0] <= limit:
        yield values, mask
        return
    for start in range(0, values.shape[0], limit):
        yield values[start : start + limit], mask[start : start + limit]


def _flush_groups(groups, batch_size: int, task: str, dataset: str, dataset_index: int):
    bucket = []
    rows = 0
    length = None
    context = None
    for values, mask, ctx in groups:
        same_window = length is None or (values.shape[-1] == length and ctx == context)
        fits = rows + values.shape[0] <= batch_size
        if bucket and (not same_window or not fits):
            yield pack_groups(
                bucket,
                task=task,
                dataset=dataset,
                dataset_index=dataset_index,
                context_length=context,
            )
            bucket, rows, length, context = [], 0, None, None
        bucket.append((values, mask))
        rows += values.shape[0]
        length = values.shape[-1]
        context = ctx
    if bucket:
        yield pack_groups(
            bucket,
            task=task,
            dataset=dataset,
            dataset_index=dataset_index,
            context_length=context,
        )


class TFSpecFormerDataset(IterableDataset):
    """
    In-memory spectra sampled as contiguous frequency slices.

    A slice keeps frequency order and shares one ``group_id``. Its window length is a
    multiple of the patch size, from ``min_past`` up to ``context_length``. Each group
    uses one mask: random, or a future time span. Frequency masking is unused.
    """

    def __init__(
        self,
        inputs: Sequence,
        forecasting_config: TFSpecFormerForecastingConfig,
        training_config: TFSpecFormerTrainingConfig,
        mode: str | DatasetMode = DatasetMode.TRAIN,
        seed: int = 0,
        forced_mode: str | None = None,
    ) -> None:
        super().__init__()
        if not hasattr(inputs, "__len__") or not hasattr(inputs, "__getitem__"):
            raise TypeError("inputs must support len() and indexing.")
        self.inputs = inputs
        self.forecasting = forecasting_config
        self.training = training_config
        self.mode = DatasetMode(mode)
        self.forced_mode = forced_mode
        self.rng = np.random.default_rng(seed)
        self.patch_size = forecasting_config.input_patch_size
        self.batch_size = (
            training_config.batch_size
            if self.mode == DatasetMode.TRAIN
            else training_config.test_batch_size
        )

    def __iter__(self) -> Iterator[dict]:
        if self.mode != DatasetMode.TRAIN:
            raise RuntimeError("Use TFSpecFormerPretrainEvalDataset for evaluation.")
        while True:
            yield self.sample_batch()

    def _series_at(self, index: int) -> torch.Tensor:
        return series_from_record(self.inputs[index])

    def _choose_mode(self) -> str:
        if self.forced_mode is not None:
            return self.forced_mode
        probs = self.training.mask_mode_probs
        keys = list(MASK_MODES)
        weights = np.array([probs[key] for key in keys], dtype=np.float64)
        weights = weights / weights.sum()
        return str(self.rng.choice(keys, p=weights))

    def sample_batch(self) -> dict:
        if len(self.inputs) == 0:
            raise RuntimeError("Cannot sample a batch from an empty dataset.")
        groups = []
        rows = 0
        failures = 0
        while rows < self.batch_size and failures < 64:
            series = self._series_at(int(self.rng.integers(0, len(self.inputs))))
            block = take_contiguous(series, self.batch_size - rows, self.rng)
            mode = resolve_mask_mode(
                self._choose_mode(),
                int(block.shape[0]),
                self.rng,
                self.training.mask_mode_probs,
            )
            sampled = sample_masked_window(
                block, mode, self.rng, self.forecasting, self.training
            )
            if sampled is None:
                failures += 1
                continue
            groups.append(sampled)
            rows += sampled[0].shape[0]
            failures = 0
        if not groups:
            raise RuntimeError(
                "Could not build a batch. Series are shorter than min_past plus one masked patch."
            )
        return pack_groups(groups)


def _require_patch_multiple(
    lengths: Sequence[int], patch_size: int, label: str
) -> None:
    for length in lengths:
        if int(length) % patch_size != 0:
            raise ValueError(
                f"{label} length {length} is not a multiple of patch size {patch_size}."
            )


class TFSpecFormerPretrainEvalDataset(IterableDataset):
    """
    Finite evaluation windows for random reconstruction and time forecast.

    Each batch is one task, one dataset, and one context length. ``values`` still
    holds the targets, and ``input_mask`` is 0 on the positions the model has to
    reconstruct. Windows slide forward by one context length.
    """

    def __init__(
        self,
        inputs,
        *,
        patch_size: int,
        batch_size: int,
        time_contexts: Sequence[int],
        horizons: Sequence[int],
        random_lengths: Sequence[int],
        random_ratio: float = 0.35,
    ) -> None:
        super().__init__()
        _require_patch_multiple(time_contexts, patch_size, "context")
        _require_patch_multiple(horizons, patch_size, "horizon")
        _require_patch_multiple(random_lengths, patch_size, "random")
        if not 0.0 <= random_ratio <= 1.0:
            raise ValueError(
                f"random_ratio must be between 0 and 1, found {random_ratio}."
            )
        self.series = coerce_named_spectra(inputs)
        self.names = [name for name, _ in self.series]
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.time_contexts = [int(length) for length in time_contexts]
        self.horizons = [int(length) for length in horizons]
        self.random_lengths = [int(length) for length in random_lengths]
        self.random_ratio = float(random_ratio)

    def __iter__(self) -> Iterator[dict]:
        for dataset_index, (name, series) in enumerate(self.series):
            yield from _flush_groups(
                self._time_examples(series),
                self.batch_size,
                "time",
                name,
                dataset_index,
            )
            yield from _flush_groups(
                self._random_examples(series, name),
                self.batch_size,
                "random",
                name,
                dataset_index,
            )

    def _time_examples(self, series: torch.Tensor):
        channels, length = series.shape
        for context in self.time_contexts:
            for horizon in self.horizons:
                total = context + horizon
                if total > length:
                    continue
                for start in range(0, length - total + 1, context):
                    window = series[:, start : start + total].clone()
                    mask = torch.ones_like(window)
                    mask[:, -horizon:] = 0
                    for values, row_mask in _chunk_rows(window, mask, self.batch_size):
                        yield values, row_mask, context

    def _random_examples(self, series: torch.Tensor, name: str):
        channels, length = series.shape
        patch = self.patch_size
        for window in self.random_lengths:
            if window > length:
                continue
            patches = window // patch
            for start in range(0, length - window + 1, window):
                chunk = series[:, start : start + window].clone()
                rng = np.random.default_rng(_stable_seed(name, window, start))
                hidden = random_hidden(
                    channels, patches, self.random_ratio, self.random_ratio, rng
                )
                mask = visible_from_hidden(hidden, patch)
                for values, row_mask in _chunk_rows(chunk, mask, self.batch_size):
                    yield values, row_mask, window


def _stable_seed(*parts) -> int:
    seed = 2166136261
    for part in parts:
        for char in str(part):
            seed ^= ord(char)
            seed = (seed * 16777619) & 0xFFFFFFFF
    return int(seed)
