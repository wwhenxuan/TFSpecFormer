import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration

from tfsformer.configuration import TFSpecFormerConfig, TFSpecFormerTrainingConfig
from tfsformer.trainer import TFSpecFormerPreTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain TFSpecFormer")
    parser.add_argument(
        "--size", default="base", choices=["tiny", "small", "base", "large"]
    )
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--eval-data-path", default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--model-params-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-training-steps", type=int, default=None)
    parser.add_argument("--num-test-steps", type=int, default=None)
    parser.add_argument("--num-warmup-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--beta1", type=float, default=None)
    parser.add_argument("--beta2", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--anneal-strategy", default=None, choices=["cos", "linear"])
    parser.add_argument("--report-to", default=None, choices=["swanlab", "none"])
    parser.add_argument("--swanlab-project", default=None)
    parser.add_argument("--swanlab-workspace", default=None)
    parser.add_argument(
        "--swanlab-mode",
        default=None,
        choices=["online", "local", "offline", "disabled"],
    )
    parser.add_argument("--swanlab-log-dir", default=None)
    parser.add_argument("--swanlab-name", default=None)
    parser.add_argument(
        "--swanlab-tags",
        default=None,
        help="Comma-separated SwanLab tags.",
    )
    args = parser.parse_args()

    training_config = TFSpecFormerTrainingConfig()
    if args.data_path is not None:
        training_config.data_paths = [args.data_path]
        training_config.data_path = args.data_path
    if args.eval_data_path is not None:
        training_config.eval_data_path = args.eval_data_path
    if args.checkpoint_path is not None:
        training_config.checkpoint_path = args.checkpoint_path
    if args.batch_size is not None:
        training_config.batch_size = args.batch_size
    if args.num_training_steps is not None:
        training_config.num_training_steps = args.num_training_steps
    if args.num_test_steps is not None:
        training_config.num_test_steps = args.num_test_steps
    if args.num_warmup_steps is not None:
        training_config.num_warmup_steps = args.num_warmup_steps
    if args.learning_rate is not None:
        training_config.learning_rate = args.learning_rate
    if args.weight_decay is not None:
        training_config.weight_decay = args.weight_decay
    if args.beta1 is not None:
        training_config.beta1 = args.beta1
    if args.beta2 is not None:
        training_config.beta2 = args.beta2
    if args.epsilon is not None:
        training_config.epsilon = args.epsilon
    if args.anneal_strategy is not None:
        training_config.anneal_strategy = args.anneal_strategy
    if args.report_to is not None:
        training_config.report_to = args.report_to
    if args.swanlab_project is not None:
        training_config.swanlab_project = args.swanlab_project
    if args.swanlab_workspace:
        training_config.swanlab_workspace = args.swanlab_workspace
    if args.swanlab_mode is not None:
        training_config.swanlab_mode = args.swanlab_mode
    if args.swanlab_log_dir:
        training_config.swanlab_log_dir = args.swanlab_log_dir
    if args.swanlab_name:
        training_config.swanlab_name = args.swanlab_name
    if args.swanlab_tags:
        training_config.swanlab_tags = [
            tag.strip() for tag in args.swanlab_tags.split(",") if tag.strip()
        ]

    model_config = TFSpecFormerConfig.from_size(args.size)
    accelerator = Accelerator(
        mixed_precision=training_config.mixed_precision,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(
            split_batches=False,
            dispatch_batches=False,
        ),
    )
    trainer = TFSpecFormerPreTrainer(
        accelerator,
        model_config,
        training_config,
        resume_from_checkpoint=args.resume,
        model_params_only=args.model_params_only,
        size=args.size,
    )
    trainer.run()


if __name__ == "__main__":
    main()
