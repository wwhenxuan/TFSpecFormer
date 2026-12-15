#!/usr/bin/env python3
"""Find a pretraining batch size that fits one training step.

The batch is random. Nothing is read from the pretraining dataset. The sequence
is the longest window training can feed the model: ``context_length`` plus the
maximum masked horizon. The step matches pretraining: fp16 autocast, backward,
and an AdamW update. Rows are one group, which is the group-attention case a
wide spectrum slice produces.

``batch_size`` in the training config is the row count before Accelerate splits
it across GPUs. The printed suggestion is per-GPU rows times ``--num-gpus``.

Examples:
  python scripts/probe_batch_size.py --size tiny --num-gpus 4
  python scripts/probe_batch_size.py --size large --gpu 0 --num-gpus 4
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfsformer.configuration import TFSpecFormerConfig, TFSpecFormerTrainingConfig
from tfsformer.modeling import TFSpecFormerModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe the largest pretraining batch that fits in GPU memory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/probe_batch_size.py --size tiny --num-gpus 4\n"
            "  python scripts/probe_batch_size.py --size large --gpu 0 --num-gpus 4\n"
        ),
    )
    parser.add_argument(
        "--size",
        default="tiny",
        choices=["tiny", "small", "base", "large"],
        help="Model preset. Default: tiny.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="CUDA device to measure. Default: 0.",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=4,
        help="GPUs the real run will split the batch across. Default: 4.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=64,
        help="First per-GPU row count to try. Default: 64.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=4096,
        help="Largest per-GPU row count to try. Default: 4096.",
    )
    parser.add_argument(
        "--headroom",
        type=float,
        default=0.90,
        help="Suggest the largest size whose peak stays under this fraction of the card. Default: 0.90.",
    )
    args = parser.parse_args()
    if args.num_gpus < 1:
        parser.error("--num-gpus must be at least 1.")
    if args.start < 1 or args.max_rows < args.start:
        parser.error("--start must be >= 1 and --max-rows must be >= --start.")
    if not 0.5 <= args.headroom <= 1.0:
        parser.error("--headroom must be between 0.5 and 1.")
    return args


def sequence_length(config: TFSpecFormerConfig) -> int:
    forecasting = config.forecasting
    return (
        forecasting.context_length
        + forecasting.max_output_patches * forecasting.input_patch_size
    )


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def release(*tensors) -> None:
    for tensor in tensors:
        del tensor
    gc.collect()
    torch.cuda.empty_cache()


class StepProbe:
    def __init__(
        self,
        model: TFSpecFormerModel,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        seq_len: int,
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.seq_len = seq_len

    def run(self, rows: int) -> int | None:
        """Return peak allocated bytes, or None when the step does not fit."""
        horizon = self.model.forecasting.max_output_patches * self.model.patch_size
        values = input_mask = group_ids = loss = None
        scaler = torch.amp.GradScaler("cuda")
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(self.device)
        try:
            values = torch.randn(rows, self.seq_len, device=self.device)
            input_mask = torch.ones(rows, self.seq_len, device=self.device)
            input_mask[:, -horizon:] = 0
            group_ids = torch.zeros(rows, dtype=torch.long, device=self.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = self.model(values, input_mask, group_ids).loss
            if loss is None:
                raise RuntimeError("Probe batch produced no loss.")
            scaler.scale(loss).backward()
            scaler.step(self.optimizer)
            scaler.update()
            torch.cuda.synchronize(self.device)
            return int(torch.cuda.max_memory_allocated(self.device))
        except RuntimeError as exc:
            if is_oom(exc):
                return None
            raise
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            release(values, input_mask, group_ids, loss)
            torch.cuda.reset_peak_memory_stats(self.device)


def search(probe: StepProbe, start: int, max_rows: int) -> list[tuple[int, int]]:
    """Grow, then binary-search. Each entry is a size that completed one step."""
    found: dict[int, int] = {}

    def attempt(rows: int) -> bool:
        if rows in found:
            return True
        print(f"trying {rows} rows...", flush=True)
        peak = probe.run(rows)
        if peak is None:
            print(f"  {rows} rows: out of memory", flush=True)
            return False
        found[rows] = peak
        print(f"  {rows} rows: peak {peak / (1024 ** 2):.0f} MiB", flush=True)
        return True

    if not attempt(start):
        return []

    low = start
    if start == max_rows:
        return sorted(found.items())
    high = min(max_rows, start * 2)
    while attempt(high):
        low = high
        if high == max_rows:
            break
        high = min(max_rows, high * 2)

    left, right = low, high
    while left + 1 < right:
        mid = (left + right) // 2
        if attempt(mid):
            left = mid
        else:
            right = mid
    return sorted(found.items())


def suggest(
    fits: list[tuple[int, int]], total: int, headroom: float
) -> tuple[int, int]:
    limit = int(total * headroom)
    under = [item for item in fits if item[1] <= limit]
    if under:
        return under[-1]
    return fits[-1]


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. This probe needs a GPU.")
    if args.gpu < 0 or args.gpu >= torch.cuda.device_count():
        raise SystemExit(
            f"--gpu {args.gpu} is outside 0..{torch.cuda.device_count() - 1}."
        )

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    config = TFSpecFormerConfig.from_size(args.size)
    seq_len = sequence_length(config)
    training = TFSpecFormerTrainingConfig()
    model = TFSpecFormerModel(config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
        betas=(training.beta1, training.beta2),
        eps=training.epsilon,
    )
    total = torch.cuda.get_device_properties(device).total_memory
    name = torch.cuda.get_device_name(device)
    print(
        f"{args.size} on {name} ({total / (1024 ** 3):.1f} GiB), "
        f"sequence {seq_len} = context {config.forecasting.context_length} "
        f"+ horizon {seq_len - config.forecasting.context_length}"
    )

    fits = search(
        StepProbe(model, optimizer, device, seq_len), args.start, args.max_rows
    )
    if not fits:
        raise SystemExit(
            f"Even {args.start} rows did not fit. Retry with a smaller --start."
        )

    rows, peak = suggest(fits, total, args.headroom)
    largest_rows, largest_peak = fits[-1]
    global_rows = rows * args.num_gpus
    within = peak <= total * args.headroom
    print()
    print(
        f"largest per GPU: {largest_rows} rows, peak {largest_peak / (1024 ** 2):.0f} MiB"
    )
    if within:
        reason = f"under {args.headroom:.0%} of the card"
    else:
        reason = "the only size that fit is above the headroom"
    print(
        f"suggested per GPU: {rows} rows, peak {peak / (1024 ** 2):.0f} MiB ({reason})"
    )
    print(
        f"suggested batch_size: {global_rows} "
        f"({rows} rows x {args.num_gpus} GPUs, split by Accelerate)"
    )


if __name__ == "__main__":
    main()
