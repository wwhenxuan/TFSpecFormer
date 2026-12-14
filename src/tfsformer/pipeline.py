"""Inference for time forecast, frequency forecast, and masked reconstruction."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import torch

from tfsformer.dataset import random_hidden, visible_from_hidden
from tfsformer.modeling import TFSpecFormerModel
from tfsformer.utils import left_pad_and_cat

TASKS = ("time", "frequency", "reconstruction")
TensorLike = torch.Tensor | np.ndarray


class TFSpecFormerPipeline:
    """
    Run one pretrained model on spectra.

    ``task="time"`` appends mask tokens after the observed samples.
    ``task="frequency"`` appends fully masked channels after the last frequency bin.
    ``task="reconstruction"`` hides existing tokens and returns the filled spectrum.
    """

    def __init__(self, model: TFSpecFormerModel) -> None:
        self.model = model
        forecasting = model.forecasting
        self.patch_size = forecasting.input_patch_size
        self.context_length = forecasting.context_length
        self.max_horizon = forecasting.max_output_patches * self.patch_size
        self.quantiles = list(forecasting.quantiles)
        self.mask_ratio_min = 0.25
        self.mask_ratio_max = 0.40

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        model = TFSpecFormerModel.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
        return cls(model)

    @torch.no_grad()
    def predict(
        self,
        inputs: TensorLike | Sequence[TensorLike],
        prediction_length: int | None = None,
        *,
        task: str = "time",
        batch_size: int = 256,
        mask_ratio: float | None = None,
        mask: TensorLike | Sequence[TensorLike] | None = None,
        seed: int = 0,
    ) -> list[torch.Tensor]:
        """
        Predict or reconstruct.

        A tensor input has shape ``(batch, freq_bins, seq_length)``. A list holds
        one spectrum per element, shaped ``(seq_length,)`` or ``(freq_bins, seq_length)``,
        and those lengths may differ. ``mask`` uses the model convention: 1 is
        visible and 0 is hidden. It is only used for reconstruction.

        Time forecasts return ``(freq_bins, n_quantiles, prediction_length)``.
        Frequency forecasts return ``(prediction_length, n_quantiles, seq_length)``.
        Reconstructions return ``(freq_bins, n_quantiles, seq_length)``.
        """
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, found {task!r}.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        spectra = normalize_inputs(inputs)
        masks = None if mask is None else normalize_inputs(mask)
        if masks is not None and len(masks) != len(spectra):
            raise ValueError(
                f"mask has {len(masks)} spectra, but inputs has {len(spectra)}."
            )
        if task in {"time", "frequency"}:
            if prediction_length is None or prediction_length < 1:
                raise ValueError(
                    f"{task} prediction_length must be a positive integer."
                )
            if task == "time" and prediction_length > self.max_horizon:
                raise ValueError(
                    f"prediction_length {prediction_length} exceeds the maximum "
                    f"horizon {self.max_horizon}."
                )

        rng = np.random.default_rng(seed)
        prepared = []
        for index, series in enumerate(spectra):
            series_mask = None if masks is None else masks[index]
            values, input_mask, meta = self._prepare_one(
                series,
                task,
                prediction_length,
                None if series_mask is None else series_mask,
                mask_ratio,
                rng,
            )
            meta["index"] = index
            prepared.append((values, input_mask, meta))

        outputs: list[torch.Tensor | None] = [None] * len(prepared)
        bucket: list[tuple[torch.Tensor, torch.Tensor, dict]] = []
        rows = 0
        for item in prepared:
            added = item[0].shape[0]
            if bucket and rows + added > batch_size:
                self._forward_bucket(bucket, outputs)
                bucket, rows = [], 0
            bucket.append(item)
            rows += added
        if bucket:
            self._forward_bucket(bucket, outputs)
        return outputs  # type: ignore[return-value]

    def _prepare_one(
        self,
        series: torch.Tensor,
        task: str,
        prediction_length: int | None,
        mask: torch.Tensor | None,
        mask_ratio: float | None,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        series = series.to(dtype=torch.float32)
        if series.shape[-1] > self.context_length:
            series = series[:, -self.context_length :].contiguous()
            if mask is not None:
                mask = mask[:, -self.context_length :].contiguous()
        channels, length = series.shape
        if mask is not None and tuple(mask.shape) != (channels, length):
            raise ValueError(
                f"mask shape {tuple(mask.shape)} does not match spectrum {(channels, length)}."
            )

        if task == "time":
            assert prediction_length is not None
            horizon = math.ceil(prediction_length / self.patch_size) * self.patch_size
            future = torch.full((channels, horizon), float("nan"), dtype=series.dtype)
            values = torch.cat((series, future), dim=-1)
            input_mask = torch.zeros(values.shape, dtype=torch.float32)
            input_mask[:, :length] = torch.isfinite(series).to(dtype=torch.float32)
            return (
                values,
                input_mask,
                {"task": task, "history": length, "keep": prediction_length},
            )

        if task == "frequency":
            assert prediction_length is not None
            extra = torch.zeros((prediction_length, length), dtype=series.dtype)
            values = torch.cat((series, extra), dim=0)
            visible = torch.isfinite(series).to(dtype=torch.float32)
            hidden = torch.zeros((prediction_length, length), dtype=torch.float32)
            input_mask = torch.cat((visible, hidden), dim=0)
            return (
                values,
                input_mask,
                {
                    "task": task,
                    "channels": channels,
                    "keep": prediction_length,
                    "time": length,
                },
            )

        input_mask = self._reconstruction_mask(series, mask, mask_ratio, rng)
        return series, input_mask, {"task": task, "time": length}

    def _reconstruction_mask(
        self,
        series: torch.Tensor,
        mask: torch.Tensor | None,
        mask_ratio: float | None,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        if mask is not None:
            visibility = mask.to(dtype=torch.float32)
            visibility = torch.where(
                torch.isfinite(series), visibility, torch.zeros_like(visibility)
            )
            return (visibility > 0).to(dtype=torch.float32)

        channels, length = series.shape
        input_mask = torch.isfinite(series).to(dtype=torch.float32)
        patches = length // self.patch_size
        if patches < 1:
            return input_mask
        if mask_ratio is None:
            ratio_min, ratio_max = self.mask_ratio_min, self.mask_ratio_max
        else:
            if not 0.0 <= mask_ratio <= 1.0:
                raise ValueError(
                    f"mask_ratio must be between 0 and 1, found {mask_ratio}."
                )
            ratio_min = ratio_max = float(mask_ratio)
        hidden = random_hidden(channels, patches, ratio_min, ratio_max, rng)
        token_visible = visible_from_hidden(hidden, self.patch_size)
        covered = patches * self.patch_size
        input_mask[:, length - covered :] = torch.minimum(
            input_mask[:, length - covered :], token_visible
        )
        return input_mask

    def _forward_bucket(
        self,
        bucket: Sequence[tuple[torch.Tensor, torch.Tensor, dict]],
        outputs: list[torch.Tensor | None],
    ) -> None:
        values = left_pad_and_cat([item[0] for item in bucket], float("nan"))
        input_mask = left_pad_and_cat([item[1] for item in bucket], 0.0)
        group_ids = torch.cat(
            [
                torch.full((item[0].shape[0],), index, dtype=torch.long)
                for index, item in enumerate(bucket)
            ]
        )
        self.model.eval()
        prediction = self.model(values, input_mask, group_ids).quantile_preds.detach()
        offset = 0
        for series, _, meta in bucket:
            rows = series.shape[0]
            piece = prediction[offset : offset + rows, :, -series.shape[-1] :]
            offset += rows
            outputs[meta["index"]] = _slice_prediction(piece, meta)


def _slice_prediction(prediction: torch.Tensor, meta: dict) -> torch.Tensor:
    task = meta["task"]
    if task == "time":
        history = meta["history"]
        return prediction[:, :, history : history + meta["keep"]]
    if task == "frequency":
        return prediction[meta["channels"] :, :, -meta["time"] :]
    return prediction[:, :, -meta["time"] :]


def normalize_inputs(inputs: TensorLike | Sequence[TensorLike]) -> list[torch.Tensor]:
    """Return one ``(freq_bins, seq_length)`` float tensor per spectrum."""
    if isinstance(inputs, Mapping):
        raise TypeError("Covariate dictionaries are not supported.")
    if isinstance(inputs, (torch.Tensor, np.ndarray)):
        array = _as_float(inputs)
        if array.ndim != 3:
            raise ValueError(
                "A tensor input must have shape (batch, freq_bins, seq_length). "
                f"Found {tuple(array.shape)}."
            )
        if array.shape[0] == 0:
            raise ValueError("inputs is empty.")
        return [array[index].contiguous() for index in range(array.shape[0])]
    if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)):
        if len(inputs) == 0:
            raise ValueError("inputs is empty.")
        spectra = []
        for item in inputs:
            if isinstance(item, Mapping):
                raise TypeError("Covariate dictionaries are not supported.")
            series = _as_float(item)
            if series.ndim == 1:
                series = series.unsqueeze(0)
            elif series.ndim != 2:
                raise ValueError(
                    "Each list element must have shape (seq_length,) or "
                    f"(freq_bins, seq_length), found {tuple(series.shape)}."
                )
            spectra.append(series.contiguous())
        return spectra
    raise TypeError(
        "inputs must be a tensor of shape (batch, freq_bins, seq_length) "
        "or a list of spectra."
    )


def _as_float(value: TensorLike) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(dtype=torch.float32)
    return torch.tensor(np.asarray(value), dtype=torch.float32)
