import copy
import os
from datetime import datetime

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
    load_spectra,
)
from tfsformer.modeling import TFSpecFormerModel
from tfsformer.utils import count_parameters, plot_forecast_grid

EVAL_TASKS = tuple(TASK_IDS)


def identity_collate(batch):
    """Return the already packed batch, keeping only tensors Accelerate can slice."""
    return {key: value for key, value in batch[0].items() if torch.is_tensor(value)}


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
            total_steps=total,
            pct_start=warmup,
            anneal_strategy=config.anneal_strategy,
        )
        return optimizer, scheduler

    def _resolve_train_inputs(self):
        if self.train_inputs is not None:
            return self.train_inputs
        paths = self.training_config.data_paths
        self.accelerator.print(f"Loading spectra from {paths}")
        spectra = load_spectra(paths)
        if not spectra:
            raise FileNotFoundError(f"No spectra found in {paths}.")
        self.accelerator.print(f"Loaded {len(spectra)} spectra into memory")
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
            frequency_channels=self.training_config.eval_frequency_channels,
            frequency_time=self.training_config.eval_frequency_time,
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
            self.accelerator.backward(outputs.loss)
            self.optimizer.step()
            self.scheduler.step()
        return outputs.loss.detach()

    @torch.no_grad()
    def _eval_step(self):
        self.model.eval()
        device = self.accelerator.device
        names = self.eval_names
        total = torch.zeros((), device=device)
        count = torch.zeros((), device=device)
        task_loss = torch.zeros(len(EVAL_TASKS), device=device)
        task_count = torch.zeros(len(EVAL_TASKS), device=device)
        data_loss = torch.zeros(len(names), device=device)
        data_count = torch.zeros(len(names), device=device)
        preview = None
        preview_task = None
        for batch in self.eval_loader:
            outputs = self.model(
                batch["values"], batch["input_mask"], batch["group_ids"]
            )
            weight = _supervised_rows(batch["values"], batch["input_mask"]).to(device)
            task_id = _scalar_id(batch.get("task_id"), len(EVAL_TASKS))
            dataset_id = _scalar_id(batch.get("dataset_id"), len(names))
            if (
                preview is None
                or (preview_task != TASK_IDS["time"] and task_id == TASK_IDS["time"])
            ) and outputs.quantile_preds is not None:
                preview = (batch, outputs.quantile_preds.detach())
                preview_task = task_id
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
        return overall, metrics, preview

    @torch.no_grad()
    def _preview_from_batch(self, batch):
        self.model.eval()
        outputs = self.model(batch["values"], batch["input_mask"], batch["group_ids"])
        self.model.train()
        if outputs.quantile_preds is None:
            return None
        return (batch, outputs.quantile_preds.detach())

    def _visualize(self, step: int, preview) -> str | None:
        batch, preds = preview
        values = batch["values"].detach().float().cpu().numpy()
        mask = batch["input_mask"].detach().float().cpu().numpy()
        preds = preds.detach().float().cpu().numpy()
        rows = []
        for index in range(min(4, values.shape[0])):
            observed = values[index] == values[index]
            visible = (mask[index] > 0) & observed
            hidden = (mask[index] <= 0) & observed
            if not hidden.any():
                continue
            rows.append(
                (values[index, visible], values[index, hidden], preds[index][:, hidden])
            )
        if not rows:
            return None
        figure = plot_forecast_grid(rows, quantiles=self.forecasting.quantiles)
        folder = os.path.join(self.checkpoint_dir, f"step-{step}")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "forecast.png")
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
        return path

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
        progress = tqdm(
            range(1, self.num_training_steps + 1),
            disable=not self.accelerator.is_main_process,
        )
        self._last_train_batch = None
        for step in progress:
            batch = train_dataset.sample_batch()
            loss = self._train_step(batch)
            loss_value = self.accelerator.gather(loss).mean().item()
            learning_rate = self.scheduler.get_last_lr()[0]
            if self.accelerator.is_main_process:
                progress.set_postfix(
                    loss=f"{loss_value:.4f}", lr=f"{learning_rate:.2e}"
                )
            self._last_train_batch = batch
            self._log(
                step,
                {
                    "step/train_loss": loss_value,
                    "step/learning_rate": learning_rate,
                },
            )

            if step % self.num_test_steps == 0 or step == self.num_training_steps:
                eval_loss, eval_metrics, preview = self._eval_step()
                if preview is None and self._last_train_batch is not None:
                    preview = self._preview_from_batch(self._last_train_batch)
                metrics = {"step/eval_loss": eval_loss, **eval_metrics}
                if self.accelerator.is_main_process and preview is not None:
                    figure_path = self._visualize(step, preview)
                    if figure_path is not None and self._swanlab is not None:
                        metrics["eval/forecast"] = self._swanlab.Image(figure_path)
                self._log(step, metrics)
                self.save_checkpoint(step, loss_value, eval_loss)

        if self._swanlab is not None:
            self._swanlab.finish()
