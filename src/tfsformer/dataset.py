import math
import os
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset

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


def bernoulli_hidden(
    channels: int, patches: int, ratio: float, rng: np.random.Generator
) -> np.ndarray:
    return rng.random((channels, patches)) < ratio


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
    for values, mask in groups:
        same_length = length is None or values.shape[-1] == length
        fits = rows + values.shape[0] <= batch_size
        if bucket and (not same_length or not fits):
            yield pack_groups(
                bucket, task=task, dataset=dataset, dataset_index=dataset_index
            )
            bucket, rows, length = [], 0, None
        bucket.append((values, mask))
        rows += values.shape[0]
        length = values.shape[-1]
    if bucket:
        yield pack_groups(
            bucket, task=task, dataset=dataset, dataset_index=dataset_index
        )


class TFSpecFormerDataset(IterableDataset):
    """
    In-memory spectra sampled as contiguous frequency slices.

    A slice keeps frequency order and shares one ``group_id``. Its window length is a
    multiple of the patch size, from ``min_past`` up to ``context_length``. Each group
    uses one mask: random, time, or frequency.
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
    Finite evaluation windows for time forecast, frequency forecast, and random fill.

    Each batch is one task and one dataset. ``values`` still holds the targets, and
    ``input_mask`` is 0 on the positions the model has to reconstruct.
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
        frequency_channels: int = MIN_FREQUENCY_CHANNELS,
        frequency_time: int = 1024,
        random_ratio: float = 0.4,
    ) -> None:
        super().__init__()
        _require_patch_multiple(time_contexts, patch_size, "context")
        _require_patch_multiple(horizons, patch_size, "horizon")
        _require_patch_multiple(random_lengths, patch_size, "random")
        if frequency_time % patch_size != 0:
            raise ValueError(
                f"frequency time {frequency_time} is not a multiple of patch size {patch_size}."
            )
        self.series = coerce_named_spectra(inputs)
        self.names = [name for name, _ in self.series]
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.time_contexts = [int(length) for length in time_contexts]
        self.horizons = [int(length) for length in horizons]
        self.random_lengths = [int(length) for length in random_lengths]
        self.frequency_channels = int(frequency_channels)
        self.frequency_time = int(frequency_time)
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
                self._frequency_examples(series),
                self.batch_size,
                "frequency",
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
                    yield from _chunk_rows(window, mask, self.batch_size)

    def _frequency_examples(self, series: torch.Tensor):
        time = self.frequency_time
        visible_channels = self.frequency_channels
        block = visible_channels + 1
        if series.shape[-1] < time or series.shape[0] < block:
            return
        usable = series[:, :time]
        views = (usable, usable.flip(0))
        for view in views:
            for start in range(0, view.shape[0] - block + 1):
                chunk = view[start : start + block].clone()
                mask = torch.ones_like(chunk)
                mask[-1] = 0
                yield chunk, mask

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
                hidden = bernoulli_hidden(channels, patches, self.random_ratio, rng)
                mask = visible_from_hidden(hidden, patch)
                yield from _chunk_rows(chunk, mask, self.batch_size)


def _stable_seed(*parts) -> int:
    seed = 2166136261
    for part in parts:
        for char in str(part):
            seed ^= ord(char)
            seed = (seed * 16777619) & 0xFFFFFFFF
    return int(seed)
