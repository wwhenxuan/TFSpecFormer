import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from accelerate import Accelerator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.support import tiny_config, tiny_training
from tfsformer.trainer import TFSpecFormerPreTrainer


class TrainerSmokeTest(unittest.TestCase):
    def test_one_step_saves_optimizer_state_and_pretrained_files(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as temp_dir:
            training = tiny_training(
                checkpoint_path=temp_dir,
                batch_size=2,
                test_batch_size=2,
                eval_time_contexts=[16],
                eval_horizons=[8],
                eval_random_lengths=[16],
                eval_frequency_channels=1,
                eval_frequency_time=32,
            )
            inputs = [{"target": torch.randn(2, 64)}]
            accelerator = Accelerator(
                cpu=True, mixed_precision="no", gradient_accumulation_steps=1
            )
            trainer = TFSpecFormerPreTrainer(
                accelerator,
                tiny_config(),
                training,
                train_inputs=inputs,
                eval_inputs=inputs,
            )
            trainer.run()
            pretrained = list(Path(temp_dir).glob("**/pretrained/config.json"))
            weights = list(Path(temp_dir).glob("**/pretrained/model.safetensors"))
            plots = list(Path(temp_dir).glob("**/step-1/**/*.jpg"))
            run_dirs = [
                path
                for path in Path(temp_dir).iterdir()
                if path.is_dir() and path.name.startswith("tfspecformer_tiny_")
            ]
            self.assertTrue(pretrained)
            self.assertTrue(weights)
            self.assertTrue(plots)
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue(
                any(path.parent.name == "context_length_16" for path in plots)
            )
            self.assertTrue(
                any(path.parent.parent.name == "reconstruction" for path in plots)
            )
            self.assertTrue(
                any(path.parent.parent.name == "time_forecast" for path in plots)
            )
            self.assertTrue(all(path.name.endswith("_gpu00.jpg") for path in plots))
            self.assertTrue(all(path.parents[2].name == "step-1" for path in plots))
            self.assertTrue(
                any(
                    path.name == "optimizer.bin" or path.suffix == ".safetensors"
                    for path in Path(temp_dir).rglob("*")
                    if "pretrained" not in path.parts
                )
            )


if __name__ == "__main__":
    unittest.main()
