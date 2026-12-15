import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.support import tiny_training
from tfsformer.configuration import TFSpecFormerForecastingConfig
from tfsformer.dataset import (
    TFSpecFormerDataset,
    TFSpecFormerPretrainEvalDataset,
    find_dataset_dirs,
    frequency_hidden,
    load_spectra,
    open_training_spectra,
    random_hidden,
    resolve_mask_mode,
    series_from_record,
    stack_dataset,
    take_contiguous,
    time_hidden,
)
from tfsformer.utils import hidden_runs, sample_patch_mask


def forecasting() -> TFSpecFormerForecastingConfig:
    return TFSpecFormerForecastingConfig(
        context_length=64,
        input_patch_size=16,
        input_patch_stride=16,
        output_patch_size=16,
        max_output_patches=2,
        quantiles=[0.1, 0.5, 0.9],
        min_past=32,
    )


class MaskSamplerTest(unittest.TestCase):
    def test_future_mask_is_a_shared_suffix(self):
        mask = sample_patch_mask(
            3,
            10,
            "future",
            future_patches=4,
            min_visible_patches=2,
            rng=np.random.default_rng(0),
        )
        self.assertTrue(np.all(mask[:, -4:]))
        self.assertFalse(np.any(mask[:, :-4]))
        self.assertTrue(np.all(mask == mask[:1]))

    def test_group_mask_is_shared_and_contiguous(self):
        mask = sample_patch_mask(
            4,
            16,
            "group",
            mask_ratio=0.25,
            min_span_patches=1,
            max_span_patches=4,
            max_mask_spans=4,
            min_visible_patches=2,
            rng=np.random.default_rng(0),
        )
        self.assertTrue(np.all(mask == mask[:1]))
        runs = hidden_runs(mask[0])
        self.assertGreater(len(runs), 0)
        self.assertLessEqual(len(runs), 4)
        self.assertTrue(all(1 <= run <= 4 for run in runs))
        self.assertGreaterEqual((~mask[0]).sum(), 2)

    def test_random_masks_can_differ_and_staggered_masks_do_differ(self):
        differed = False
        for seed in range(8):
            mask = sample_patch_mask(
                4,
                16,
                "random",
                mask_ratio=0.25,
                min_span_patches=1,
                max_span_patches=4,
                max_mask_spans=4,
                min_visible_patches=2,
                rng=np.random.default_rng(seed),
            )
            for row in mask:
                runs = hidden_runs(row)
                self.assertLessEqual(len(runs), 4)
                self.assertTrue(all(1 <= run <= 4 for run in runs))
                self.assertGreaterEqual((~row).sum(), 2)
            differed = differed or not np.all(mask == mask[:1])
        self.assertTrue(differed)

        staggered = sample_patch_mask(
            4,
            16,
            "staggered",
            mask_ratio=0.25,
            min_span_patches=1,
            max_span_patches=4,
            max_mask_spans=4,
            min_visible_patches=2,
            rng=np.random.default_rng(0),
        )
        self.assertFalse(np.array_equal(staggered[0], staggered[1]))
        self.assertTrue(np.array_equal(staggered[0], staggered[2]))


def _block_in_source(block: torch.Tensor, source: torch.Tensor) -> bool:
    channels, length = block.shape
    for start_channel in range(source.shape[0] - channels + 1):
        for start_time in range(source.shape[1] - length + 1):
            if torch.equal(
                block,
                source[
                    start_channel : start_channel + channels,
                    start_time : start_time + length,
                ],
            ):
                return True
    return False


class SpectrumBatchTest(unittest.TestCase):
    def setUp(self):
        self.forecasting = forecasting()

    def test_targets_record_is_transposed_to_frequency_time(self):
        stored = np.arange(6 * 4, dtype=np.float32).reshape(6, 4)
        series = series_from_record(
            {"targets": stored, "info": {"n_time": 6, "n_freq": 4}}
        )
        self.assertEqual(tuple(series.shape), (4, 6))
        self.assertTrue(
            torch.equal(series, torch.from_numpy(np.ascontiguousarray(stored.T)))
        )
        univariate = series_from_record({"target": torch.arange(5)})
        self.assertEqual(tuple(univariate.shape), (1, 5))

    def test_nested_targets_load_and_skip_empty_time_series(self):
        stored = np.arange(5 * 3, dtype=np.float32).reshape(5, 3)
        from datasets import Dataset

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = root / "ElectroSense" / "Rapallo" / "Sep_1"
            session.mkdir(parents=True)
            Dataset.from_dict({"targets": [stored.tolist()]}).save_to_disk(str(session))
            (root / "time_series").mkdir()
            self.assertEqual(
                find_dataset_dirs(str(root / "ElectroSense")), [str(session)]
            )
            self.assertEqual(
                load_spectra([str(root / "missing"), str(root / "time_series")]), []
            )
            loaded = load_spectra(
                [str(root / "ElectroSense"), str(root / "time_series")]
            )
        self.assertEqual(len(loaded), 1)
        self.assertEqual(tuple(loaded[0].shape), (3, 5))
        self.assertTrue(
            torch.equal(loaded[0], torch.from_numpy(np.ascontiguousarray(stored.T)))
        )

    def test_each_process_reads_its_own_numbered_shard(self):
        from datasets import Dataset

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "train"
            first = np.arange(4 * 3, dtype=np.float32).reshape(4, 3)
            second = np.arange(2 * 5, dtype=np.float32).reshape(2, 5) + 10
            later = np.arange(2 * 6, dtype=np.float32).reshape(2, 6) + 7
            Dataset.from_dict(
                {
                    "targets": [first.tolist(), [[], [], []], later.tolist()],
                    "info": [
                        {"n_time": 4, "n_freq": 3},
                        {"n_time": 3, "n_freq": 0},
                        {"n_time": 2, "n_freq": 6},
                    ],
                }
            ).save_to_disk(str(root / "0"))
            Dataset.from_dict(
                {
                    "targets": [second.tolist()],
                    "info": [{"n_time": 2, "n_freq": 5}],
                }
            ).save_to_disk(str(root / "1"))
            shard0 = open_training_spectra(str(root), 0)
            shard1 = open_training_spectra(str(root), 1)
        self.assertEqual(Path(shard0.path).name, "0")
        self.assertEqual(Path(shard1.path).name, "1")
        self.assertEqual(len(shard0), 2)
        self.assertEqual(len(shard1), 1)
        self.assertIs(shard0[0], shard0.rows[0])
        self.assertIs(shard1[0], shard1.rows[0])
        self.assertEqual(tuple(shard0[0].shape), (3, 4))
        self.assertEqual(tuple(shard0[1].shape), (6, 2))
        self.assertEqual(tuple(shard1[0].shape), (5, 2))
        self.assertTrue(
            torch.equal(shard0[0], torch.from_numpy(np.ascontiguousarray(first.T)))
        )
        self.assertTrue(
            torch.equal(shard0[1], torch.from_numpy(np.ascontiguousarray(later.T)))
        )

    def test_eval_rows_stack_in_id_order(self):
        from datasets import Dataset

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "Site"
            Dataset.from_dict(
                {
                    "target": [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]],
                    "id": ["Site_1", "Site_0"],
                    "dataset": ["Site", "Site"],
                }
            ).save_to_disk(str(folder))
            name, spectrum = stack_dataset(str(folder))
        self.assertEqual(name, "Site")
        self.assertTrue(torch.equal(spectrum[0], torch.tensor([4.0, 5.0, 6.0, 7.0])))
        self.assertTrue(torch.equal(spectrum[1], torch.tensor([0.0, 1.0, 2.0, 3.0])))

    def test_contiguous_slice_keeps_frequency_order(self):
        source = torch.arange(12 * 160, dtype=torch.float32).reshape(12, 160)
        block = take_contiguous(source, 5, np.random.default_rng(1))
        self.assertLessEqual(block.shape[0], 5)
        self.assertTrue(_block_in_source(block, source))

        narrow = torch.arange(4 * 160, dtype=torch.float32).reshape(4, 160)
        training = tiny_training(batch_size=10)
        dataset = TFSpecFormerDataset(
            [{"target": narrow}],
            self.forecasting,
            training,
            mode="train",
            seed=0,
            forced_mode="random",
        )
        batch = dataset.sample_batch()
        self.assertEqual(batch["values"].shape[0], 10)
        ids = batch["group_ids"].tolist()
        self.assertEqual(ids, sorted(ids))
        previous = -1
        seen = set()
        for group_id in ids:
            if group_id != previous:
                self.assertEqual(group_id, previous + 1)
                self.assertNotIn(group_id, seen)
                seen.add(group_id)
                previous = group_id
        self.assertGreaterEqual(len(seen), 3)
        for group_id in seen:
            rows = batch["values"][batch["group_ids"] == group_id]
            finite = torch.isfinite(rows[0])
            self.assertTrue(torch.equal(torch.isfinite(rows), finite.expand_as(rows)))
            self.assertTrue(_block_in_source(rows[:, finite], narrow))

    def test_random_time_and_frequency_masks_follow_the_ratios(self):
        probs = {"random": 0.6, "time": 0.3, "frequency": 0.1}
        rng = np.random.default_rng(0)
        fallback = [resolve_mask_mode("frequency", 4, rng, probs) for _ in range(20)]
        self.assertTrue(set(fallback) <= {"random", "time"})

        hidden_tokens = random_hidden(10, 100, 0.25, 0.40, np.random.default_rng(0))
        counts = hidden_tokens.sum(axis=1)
        self.assertTrue(np.all((counts >= 25) & (counts <= 40)))
        self.assertGreater(len(set(counts.tolist())), 1)

        training = tiny_training(batch_size=4)
        source = torch.arange(4 * 160, dtype=torch.float32).reshape(4, 160)
        dataset = TFSpecFormerDataset(
            [{"target": source}],
            self.forecasting,
            training,
            seed=1,
            forced_mode="random",
        )
        batch = dataset.sample_batch()
        patch = self.forecasting.input_patch_size
        for row in range(batch["values"].shape[0]):
            real = torch.isfinite(batch["values"][row])
            hidden_steps = int(((batch["input_mask"][row] == 0) & real).sum())
            patches = int(real.sum()) // patch
            self.assertEqual(hidden_steps % patch, 0)
            hidden_patches = hidden_steps // patch
            low = min(int(round(0.25 * patches)), patches - 1)
            high = min(int(round(0.40 * patches)), patches - 1)
            self.assertGreaterEqual(hidden_patches, low)
            self.assertLessEqual(hidden_patches, high)
            self.assertGreaterEqual(patches - hidden_patches, 1)

        training = tiny_training(batch_size=1)
        dataset = TFSpecFormerDataset(
            [{"target": torch.arange(160, dtype=torch.float32)}],
            self.forecasting,
            training,
            seed=2,
            forced_mode="time",
        )
        batch = dataset.sample_batch()
        real = torch.isfinite(batch["values"][0])
        segment = batch["input_mask"][0, real]
        hidden = 0
        while hidden < segment.numel() and segment[-(hidden + 1)] == 0:
            hidden += 1
        patches = int(segment.numel()) // patch
        hidden_patches = hidden // patch
        self.assertEqual(hidden % patch, 0)
        self.assertGreaterEqual(hidden_patches, 1)
        self.assertLessEqual(hidden_patches, min(2, int(math.floor(0.4 * patches))))
        self.assertTrue(torch.all(segment[:-hidden] == 1))
        self.assertGreaterEqual(segment.numel() - hidden, 32)
        self.assertEqual(batch["group_ids"].tolist(), [0])

        pure = np.zeros(10, dtype=bool)
        pure[-3:] = True
        for seed in range(20):
            hidden_tokens = time_hidden(8, 10, 3, np.random.default_rng(seed))
            covariate = 0
            for row in hidden_tokens:
                if np.array_equal(row, pure):
                    continue
                covariate += 1
                self.assertLessEqual(int(row.sum()), int(round(0.25 * 10)))
            self.assertLessEqual(covariate, 2)

        hidden_channels = frequency_hidden(8, 5, 0.25, np.random.default_rng(0))
        wiped = hidden_channels.all(axis=1)
        kept = ~hidden_channels.any(axis=1)
        self.assertEqual(int(wiped.sum()), 2)
        self.assertEqual(int(kept.sum()), 6)
        self.assertTrue(np.all(wiped | kept))

    def test_eval_windows_place_time_and_random_masks(self):
        spectrum = torch.arange(12 * 96, dtype=torch.float32).reshape(12, 96)
        dataset = TFSpecFormerPretrainEvalDataset(
            [("toy", spectrum)],
            patch_size=16,
            batch_size=6,
            time_contexts=(32,),
            horizons=(16,),
            random_lengths=(32,),
            random_ratio=0.35,
        )
        batches = list(dataset)
        again = list(dataset)
        time_batches = [batch for batch in batches if batch["task"] == "time"]
        random_batches = [batch for batch in batches if batch["task"] == "random"]

        self.assertEqual(len(time_batches), 4)
        self.assertTrue(torch.equal(time_batches[0]["values"], spectrum[:6, :48]))
        self.assertTrue(torch.equal(time_batches[1]["values"], spectrum[6:, :48]))
        self.assertTrue(torch.all(time_batches[0]["input_mask"][:, :-16] == 1))
        self.assertTrue(torch.all(time_batches[0]["input_mask"][:, -16:] == 0))
        self.assertTrue(torch.all(time_batches[0]["context_length"] == 32))
        self.assertEqual(time_batches[0]["group_ids"].tolist(), [0, 0, 0, 0, 0, 0])
        self.assertEqual(time_batches[0]["dataset"], "toy")
        self.assertFalse(any(batch["task"] == "frequency" for batch in batches))

        self.assertEqual(random_batches[0]["values"].shape, (6, 32))
        self.assertTrue(torch.equal(random_batches[0]["values"], spectrum[:6, :32]))
        self.assertTrue(torch.all(random_batches[0]["context_length"] == 32))
        mask = random_batches[0]["input_mask"]
        hidden_tokens = (mask[:, ::16] == 0).sum(dim=-1)
        self.assertTrue(torch.all(hidden_tokens == round(0.35 * (32 // 16))))
        for start in range(0, mask.shape[-1], 16):
            self.assertTrue(
                torch.all(mask[:, start : start + 16] == mask[:, start : start + 1])
            )
        for left, right in zip(batches, again):
            self.assertTrue(torch.equal(left["input_mask"], right["input_mask"]))
            self.assertEqual(left["task"], right["task"])


if __name__ == "__main__":
    unittest.main()
