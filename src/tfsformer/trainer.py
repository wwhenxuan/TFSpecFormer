import copy
import os
from datetime import datetime

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

from tfsformer.configuration import (
    DatasetMode,
    TFSpecFormerConfig,
    TFSpecFormerTrainingConfig,
)
from tfsformer.dataset import (
    TASK_IDS,
    TFSpecFormerDataset,
    TFSpecFormerPretrainEvalDataset,
    open_training_spectra,
)
from tfsformer.modeling import TFSpecFormerModel
from tfsformer.utils import (
    count_parameters,
    plot_masked_reconstruction,
    plot_time_forecast,
)

EVAL_TASKS = tuple(TASK_IDS)
VISUAL_SAMPLES = 36
VISUAL_DIRS = {"random": "reconstruction", "time": "time_forecast"}


def identity_collate(batch):
    """Return the already packed batch, keeping only tensors Accelerate can slice."""
    return {key: value for key, value in batch[0].items() if torch.is_tensor(value)}


class _RowReservoir:
    """Keep a fixed number of rows chosen uniformly from a stream."""

    def __init__(self, limit: int, seed: int) -> None:
        self.limit = limit
        self.rng = np.random.default_rng(seed)
        self.seen = 0
        self.rows = []

    def add(self, series: torch.Tensor, mask: torch.Tensor, pred: torch.Tensor) -> None:
        item = (
            series.detach().float().cpu().clone(),
            mask.detach().float().cpu().clone(),
            pred.detach().float().cpu().clone(),
        )
        self.seen += 1
        if len(self.rows) < self.limit:
            self.rows.append(item)
            return
        slot = int(self.rng.integers(0, self.seen))
        if slot < self.limit:
            self.rows[slot] = item


def _supervised_rows(values: torch.Tensor, input_mask: torch.Tensor) -> torch.Tensor:
    """Count rows that have at least one finite target hidden from the model."""
    hidden = torch.isfinite(values) & (input_mask <= 0)
    return hidden.any(dim=-1).sum().float()


def _scalar_id(value, size: int) -> int | None:
    if value is None or size <= 0:
        return None
    if torch.is_tensor(value):
        index = int(value.detach().reshape(-1)[0].item())
    else:
        index = int(value)
    if index < 0 or index >= size:
        return None
    return index


class TFSpecFormerPreTrainer(object):
    """Accelerate pretrainer: quantile loss, periodic forecast plots, dual checkpoints."""

    def __init__(
        self,
        accelerator: Accelerator,
        model_config: TFSpecFormerConfig,
        training_config: TFSpecFormerTrainingConfig,
        resume_from_checkpoint: str | None = None,
        model_params_only: bool = False,
        train_inputs=None,
        eval_inputs=None,
        size: str = "tiny",
    ) -> None:
        self.accelerator = accelerator
        self.model_config = model_config
        self.training_config = training_config
        self.size = size
        self.forecasting = model_config.forecasting
        self.resume_from_checkpoint = resume_from_checkpoint
        self.model_params_only = model_params_only
        self.train_inputs = train_inputs
        self.eval_inputs = eval_inputs
        self.num_training_steps = training_config.num_training_steps
        self.num_test_steps = training_config.num_test_steps
        self._swanlab = None

        self.model = TFSpecFormerModel(model_config)
        if accelerator.is_main_process:
            total, trainable = count_parameters(self.model)
            accelerator.print(f"Parameters: {trainable:,} trainable / {total:,} total")
        self.optimizer, self.scheduler = self._build_optimizer()
        self._prepare_checkpoint_dir()

    def _prepare_checkpoint_dir(self) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        holder = [stamp] if self.accelerator.is_main_process else [None]
        if self.accelerator.num_processes > 1:
            broadcast_object_list(holder, from_process=0)
        self.run_name = f"tfspecformer_{self.size}_{holder[0]}"
        self.checkpoint_dir = os.path.join(
            self.training_config.checkpoint_path, self.run_name
        )
        if self.accelerator.is_main_process:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.accelerator.wait_for_everyone()

    def _build_optimizer(self):
        config = self.training_config
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(config.beta1, config.beta2),
            eps=config.epsilon,
        )
        total = max(config.num_training_steps, 1)
        warmup = min(max(config.num_warmup_steps / total, 1e-4), 0.9)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.learning_rate,
            total_steps=total * self.accelerator.num_processes,
            pct_start=warmup,
            anneal_strategy=config.anneal_strategy,
        )
        return optimizer, scheduler

    def _resolve_train_inputs(self):
        if self.train_inputs is not None:
            return self.train_inputs
        paths = self.training_config.data_paths
        spectra = open_training_spectra(paths, self.accelerator.process_index)
        if len(spectra) == 0:
            raise FileNotFoundError(f"No spectra found in {paths}.")
        print(
            f"Process {self.accelerator.process_index} loaded {spectra.path} "
            f"into memory ({len(spectra)} rows).",
            flush=True,
        )
        return spectra

    def _rows_per_process(self, rows: int) -> int:
        """Share a global row count evenly. Each process then samples whole groups."""
        world = max(self.accelerator.num_processes, 1)
        if rows < world or rows % world != 0:
            raise ValueError(
                f"batch size {rows} must be a positive multiple of the process count ({world})."
            )
        return rows // world

    def _build_loaders(self):
        train_inputs = self._resolve_train_inputs()
        eval_inputs = (
            self.eval_inputs
            if self.eval_inputs is not None
            else self.training_config.eval_data_path
        )
        local_rows = self._rows_per_process(self.training_config.batch_size)
        local_training = copy.copy(self.training_config)
        local_training.batch_size = local_rows
        self.accelerator.print(
            f"Each process samples {local_rows} rows "
            f"({self.training_config.batch_size} across {self.accelerator.num_processes} processes)."
        )
        train_dataset = TFSpecFormerDataset(
            train_inputs,
            self.forecasting,
            local_training,
            mode=DatasetMode.TRAIN,
            seed=self.accelerator.process_index,
        )
        eval_dataset = TFSpecFormerPretrainEvalDataset(
            eval_inputs,
            patch_size=self.forecasting.input_patch_size,
            batch_size=self.training_config.test_batch_size,
            time_contexts=self.training_config.eval_time_contexts,
            horizons=self.training_config.eval_horizons,
            random_lengths=self.training_config.eval_random_lengths,
            random_ratio=self.training_config.eval_random_ratio,
        )
        self.eval_names = list(eval_dataset.names)
        if not self.eval_names:
            self.accelerator.print(
                f"No eval spectra at {self.training_config.eval_data_path}"
            )
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=1,
            collate_fn=identity_collate,
            num_workers=0,
            drop_last=True,
        )
        return train_dataset, eval_loader

    def _setup_logging(self) -> None:
        if (
            self.training_config.report_to != "swanlab"
            or not self.accelerator.is_main_process
        ):
            return
        import swanlab

        config = self.training_config
        experiment_name = getattr(config, "swanlab_name", None) or self.run_name
        init_kwargs = {
            "project": config.swanlab_project,
            "experiment_name": experiment_name,
            "config": {
                "model": self.model_config.to_dict(),
                "training": config.to_dict(),
            },
            "mode": config.swanlab_mode,
        }
        workspace = getattr(config, "swanlab_workspace", None)
        log_dir = getattr(config, "swanlab_log_dir", None)
        tags = getattr(config, "swanlab_tags", None)
        if workspace:
            init_kwargs["workspace"] = workspace
        if log_dir:
            init_kwargs["log_dir"] = log_dir
        if tags:
            init_kwargs["tags"] = list(tags)
        swanlab.init(**init_kwargs)
        self._swanlab = swanlab

    def _log(self, step: int, metrics: dict) -> None:
        if self._swanlab is None or not metrics:
            return
        self._swanlab.log(metrics, step=step)

    def _load_model_weights(self, path: str) -> None:
        from safetensors.torch import load_file

        candidates = [
            os.path.join(path, "pretrained", "model.safetensors"),
            os.path.join(path, "model.safetensors"),
        ]
        weight_path = next(
            candidate for candidate in candidates if os.path.isfile(candidate)
        )
        self.model.load_state_dict(load_file(weight_path), strict=False)
        self.accelerator.print(f"Loaded weights from {weight_path}")

    def _train_step(self, batch) -> torch.Tensor:
        self.model.train()
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(
                batch["values"], batch["input_mask"], batch["group_ids"]
            )
            if outputs.loss is None:
                raise RuntimeError("Training batch has no masked targets to supervise.")
            # A non-finite loss would write NaNs into the weights. Drop the step.
            if not torch.isfinite(outputs.loss):
                self.model.zero_grad(set_to_none=True)
                self.scheduler.step()
                return outputs.loss.detach()
            self.accelerator.backward(outputs.loss)
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
        return outputs.loss.detach()

    def _visual_quota(self, lengths: list[int]) -> dict[int, int]:
        """Draw 36 random channels for every context length of one task."""
        return {int(length): VISUAL_SAMPLES for length in lengths}

    def _reservoirs_for_eval(self) -> dict[tuple[str, int], _RowReservoir]:
        quotas = {
            "random": self._visual_quota(self.training_config.eval_random_lengths),
            "time": self._visual_quota(self.training_config.eval_time_contexts),
        }
        rank = self.accelerator.process_index
        reservoirs = {}
        for task, lengths in quotas.items():
            for context, limit in lengths.items():
                if limit < 1:
                    continue
                reservoirs[(task, context)] = _RowReservoir(
                    limit,
                    seed=rank * 1_000_003 + context + (0 if task == "random" else 17),
                )
        return reservoirs

    def _remember_rows(self, reservoirs, batch, preds) -> None:
        task_id = _scalar_id(batch.get("task_id"), len(EVAL_TASKS))
        if task_id is None or preds is None or "context_length" not in batch:
            return
        task = EVAL_TASKS[task_id]
        values = batch["values"]
        mask = batch["input_mask"]
        hidden = torch.isfinite(values) & (mask <= 0)
        for index in range(values.shape[0]):
            if not bool(hidden[index].any()):
                continue
            context = int(batch["context_length"][index].item())
            reservoir = reservoirs.get((task, context))
            if reservoir is None:
                continue
            reservoir.add(values[index], mask[index], preds[index])

    def _save_channel_plot(self, series, mask, pred, path: str, task: str) -> bool:
        series_np = series.numpy()
        mask_np = mask.numpy()
        pred_np = pred.numpy()
        observed = np.isfinite(series_np)
        hidden = (mask_np <= 0) & observed
        if not hidden.any():
            return False
        quantiles = self.forecasting.quantiles
        if task == "random":
            figure = plot_masked_reconstruction(
                series_np, hidden, pred_np, quantiles=quantiles
            )
        else:
            figure = plot_time_forecast(
                series_np, hidden, pred_np, quantiles=quantiles, max_context=768
            )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        figure.savefig(path, dpi=256, bbox_inches="tight")
        plt.close(figure)
        return True

    def _save_visuals(self, step: int, reservoirs) -> list[str]:
        rank = self.accelerator.process_index
        root = os.path.join(self.checkpoint_dir, f"step-{step}")
        saved = []
        for (task, context), reservoir in reservoirs.items():
            folder = os.path.join(root, VISUAL_DIRS[task], f"context_length_{context}")
            for index, (series, mask, pred) in enumerate(reservoir.rows):
                path = os.path.join(folder, f"{index}_gpu{rank:02d}.jpg")
                if self._save_channel_plot(series, mask, pred, path, task):
                    saved.append(path)
        return saved

    @torch.no_grad()
    def _eval_step(self, step: int):
        self.model.eval()
        device = self.accelerator.device
        names = self.eval_names
        total = torch.zeros((), device=device)
        count = torch.zeros((), device=device)
        task_loss = torch.zeros(len(EVAL_TASKS), device=device)
        task_count = torch.zeros(len(EVAL_TASKS), device=device)
        data_loss = torch.zeros(len(names), device=device)
        data_count = torch.zeros(len(names), device=device)
        reservoirs = self._reservoirs_for_eval()
        for batch in self.eval_loader:
            outputs = self.model(
                batch["values"], batch["input_mask"], batch["group_ids"]
            )
            if outputs.quantile_preds is not None:
                self._remember_rows(reservoirs, batch, outputs.quantile_preds)
            weight = _supervised_rows(batch["values"], batch["input_mask"]).to(device)
            task_id = _scalar_id(batch.get("task_id"), len(EVAL_TASKS))
            dataset_id = _scalar_id(batch.get("dataset_id"), len(names))
            if outputs.loss is None or float(weight) <= 0:
                continue
            weighted = outputs.loss.detach().float() * weight
            total = total + weighted
            count = count + weight
            if task_id is not None:
                task_loss[task_id] = task_loss[task_id] + weighted
                task_count[task_id] = task_count[task_id] + weight
            if dataset_id is not None:
                data_loss[dataset_id] = data_loss[dataset_id] + weighted
                data_count[dataset_id] = data_count[dataset_id] + weight
        total = self.accelerator.reduce(total, reduction="sum")
        count = self.accelerator.reduce(count, reduction="sum")
        task_loss = self.accelerator.reduce(task_loss, reduction="sum")
        task_count = self.accelerator.reduce(task_count, reduction="sum")
        data_loss = self.accelerator.reduce(data_loss, reduction="sum")
        data_count = self.accelerator.reduce(data_count, reduction="sum")
        saved = self._save_visuals(step, reservoirs)
        self.model.train()
        overall = (total / count.clamp(min=1)).item()
        metrics = {"mask/all": overall}
        for index, name in enumerate(EVAL_TASKS):
            if float(task_count[index]) > 0:
                metrics[f"mask/{name}"] = (task_loss[index] / task_count[index]).item()
        for index, name in enumerate(names):
            if float(data_count[index]) > 0:
                metrics[f"dataset/{name}"] = (
                    data_loss[index] / data_count[index]
                ).item()
        return overall, metrics, saved

    def save_checkpoint(self, step: int, train_loss: float, eval_loss: float) -> None:
        folder = os.path.join(self.checkpoint_dir, f"step-{step}")
        os.makedirs(folder, exist_ok=True)
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(folder, safe_serialization=True)
        if self.accelerator.is_main_process:
            unwrapped = self.accelerator.unwrap_model(self.model)
            unwrapped.save_pretrained(os.path.join(folder, "pretrained"))
            self.accelerator.print(
                f"Saved checkpoint to {folder} "
                f"(train {train_loss:.5f}, eval {eval_loss:.5f})"
            )
        self.accelerator.wait_for_everyone()

    def run(self) -> None:
        if self.resume_from_checkpoint and self.model_params_only:
            self._load_model_weights(self.resume_from_checkpoint)

        train_dataset, eval_loader = self._build_loaders()
        self.model, self.optimizer, self.scheduler, eval_loader = (
            self.accelerator.prepare(
                self.model, self.optimizer, self.scheduler, eval_loader
            )
        )
        self.train_dataset = train_dataset
        self.eval_loader = eval_loader
        if self.resume_from_checkpoint and not self.model_params_only:
            self.accelerator.load_state(self.resume_from_checkpoint)

        self._setup_logging()
        progress = self._open_train_progress(0)
        for step in range(1, self.num_training_steps + 1):
            batch = train_dataset.sample_batch()
            loss = self._train_step(batch)
            loss_value = self.accelerator.gather(loss).mean().item()
            learning_rate = self.scheduler.get_last_lr()[0]
            progress.update(1)
            progress.set_description(f"[Training Step {step}: Loss: {loss_value:.4f}]")
            progress.set_postfix(lr=f"{learning_rate:.2e}")
            self._log(
                step,
                {
                    "step/train_loss": loss_value,
                    "step/learning_rate": learning_rate,
                },
            )

            if step % self.num_test_steps == 0 or step == self.num_training_steps:
                eval_loss, eval_metrics, saved = self._eval_step(step)
                metrics = {"step/eval_loss": eval_loss, **eval_metrics}
                if self._swanlab is not None:
                    for label, token in (
                        ("eval/reconstruction", "reconstruction"),
                        ("eval/time_forecast", "time_forecast"),
                    ):
                        match = next(
                            (
                                path
                                for path in saved
                                if f"{os.sep}{token}{os.sep}" in path
                            ),
                            None,
                        )
                        if match is not None:
                            metrics[label] = self._swanlab.Image(match)
                self._log(step, metrics)
                self.save_checkpoint(step, loss_value, eval_loss)
                progress.close()
                progress = (
                    self._open_train_progress(step)
                    if step < self.num_training_steps
                    else None
                )

        if progress is not None:
            progress.close()
        if self._swanlab is not None:
            self._swanlab.finish()

    def _steps_until_next_test(self, step: int) -> int:
        """Training steps from ``step`` until the next evaluation."""
        remaining = self.num_training_steps - step
        if remaining <= 0:
            return 0
        into_interval = step % self.num_test_steps
        until_test = self.num_test_steps - into_interval
        return min(until_test, remaining)

    def _open_train_progress(self, step: int):
        """Bar covering only the steps up to the next test."""
        return tqdm(
            total=self._steps_until_next_test(step),
            disable=not self.accelerator.is_main_process,
            leave=False,
        )
