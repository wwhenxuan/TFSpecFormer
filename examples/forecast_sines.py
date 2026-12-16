"""Forecast synthetic sine waves with a pretrained TFSpecFormer checkpoint.

The first image is ten pure sines at different frequencies. The second is ten
mixtures, each a sum of three of those frequencies. Both use a 512-step context
and a 256-step forecast, which is the longest horizon this checkpoint can emit.

Run from the repository root:

    python examples/forecast_sines.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tfsformer.pipeline import TFSpecFormerPipeline

DEFAULT_CHECKPOINT = (
    ROOT
    / "checkpoints"
    / "tfspecformer_tiny_20261215_225319"
    / "step-67500"
    / "pretrained"
)
CONTEXT = 512
HORIZON = 256
FREQUENCIES = np.array([1, 2, 3, 4, 5, 6, 8, 10, 13, 16], dtype=np.float64)


def sine(time: np.ndarray, cycles: float, phase: float = 0.0) -> np.ndarray:
    """Unit sine with ``cycles`` periods across the context window."""
    return np.sin(2 * np.pi * cycles * time / CONTEXT + phase)


def pure_sines(time: np.ndarray) -> list[tuple[str, np.ndarray]]:
    return [(f"{cycles:g} cycles", sine(time, cycles)) for cycles in FREQUENCIES]


def mixed_sines(time: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Each row sums three different frequencies from ``FREQUENCIES``."""
    count = len(FREQUENCIES)
    waves = []
    for index in range(count):
        parts = (
            FREQUENCIES[index],
            FREQUENCIES[(index + 3) % count],
            FREQUENCIES[(index + 6) % count],
        )
        wave = (
            sine(time, parts[0])
            + 0.6 * sine(time, parts[1], phase=0.4)
            + 0.35 * sine(time, parts[2], phase=1.1)
        )
        label = " + ".join(f"{cycles:g}" for cycles in parts)
        waves.append((label, wave))
    return waves


def forecast(
    pipeline: TFSpecFormerPipeline, waves: list[np.ndarray]
) -> list[np.ndarray]:
    """Return one ``(quantiles, horizon)`` array per series."""
    context = [wave[:CONTEXT] for wave in waves]
    predictions = pipeline.predict(context, prediction_length=HORIZON, task="time")
    forecasts = []
    for prediction in predictions:
        # (channels, quantiles, horizon) -> (quantiles, horizon)
        forecasts.append(prediction[0].detach().cpu().numpy())
    return forecasts


def save_figure(
    waves: list[tuple[str, np.ndarray]],
    forecasts: list[np.ndarray],
    quantiles: list[float],
    path: Path,
    title: str,
) -> None:
    median = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
    figure, axes = plt.subplots(
        len(waves), 1, figsize=(20, 2.15 * len(waves)), dpi=120, sharex=True
    )
    if len(waves) == 1:
        axes = [axes]
    context_time = np.arange(CONTEXT)
    future_time = np.arange(CONTEXT, CONTEXT + HORIZON)
    for axis, (label, wave), prediction in zip(axes, waves, forecasts):
        axis.plot(
            context_time, wave[:CONTEXT], color="royalblue", label="context", zorder=2
        )
        axis.plot(
            future_time, wave[CONTEXT:], color="royalblue", label="target", zorder=2
        )
        axis.plot(
            future_time,
            prediction[median],
            color="darkorange",
            linestyle="--",
            label="prediction",
            zorder=3,
        )
        axis.fill_between(
            future_time,
            prediction[0],
            prediction[-1],
            color="darkorange",
            alpha=0.25,
            label="interval",
            zorder=1,
        )
        axis.axvline(CONTEXT, color="0.7", linewidth=0.8)
        axis.set_ylabel(label, fontsize=8)
        axis.grid(alpha=0.2)
    axes[0].legend(loc="upper left", fontsize=8, ncol=4)
    axes[0].set_title(title)
    axes[-1].set_xlabel("time")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "examples",
        help="Directory for sine_waves.png and sine_mixtures.png.",
    )
    args = parser.parse_args()
    if not args.checkpoint.is_dir():
        raise SystemExit(f"Checkpoint directory not found: {args.checkpoint}")

    pipeline = TFSpecFormerPipeline.from_pretrained(str(args.checkpoint))
    pipeline.model.eval()
    time = np.arange(CONTEXT + HORIZON, dtype=np.float64)
    pure = pure_sines(time)
    mixed = mixed_sines(time)
    pure_forecasts = forecast(pipeline, [wave for _, wave in pure])
    mixed_forecasts = forecast(pipeline, [wave for _, wave in mixed])
    save_figure(
        pure,
        pure_forecasts,
        pipeline.quantiles,
        args.output_dir / "sine_waves.png",
        "Pure sines, 512-step context and 256-step forecast",
    )
    save_figure(
        mixed,
        mixed_forecasts,
        pipeline.quantiles,
        args.output_dir / "sine_mixtures.png",
        "Sums of three sines, 512-step context and 256-step forecast",
    )
    print(f"Saved {args.output_dir / 'sine_waves.png'}")
    print(f"Saved {args.output_dir / 'sine_mixtures.png'}")


if __name__ == "__main__":
    main()
