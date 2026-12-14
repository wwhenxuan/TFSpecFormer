import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.support import tiny_config
from tfsformer.modeling import TFSpecFormerModel
from tfsformer.pipeline import TFSpecFormerPipeline, normalize_inputs


class PipelinePredictTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = TFSpecFormerModel(tiny_config())
        self.pipeline = TFSpecFormerPipeline(self.model)
        self.quantiles = 3

    def test_tensor_and_heterogeneous_list_normalize(self):
        batch = torch.randn(2, 3, 16)
        spectra = normalize_inputs(batch)
        self.assertEqual(len(spectra), 2)
        self.assertEqual(tuple(spectra[0].shape), (3, 16))
        mixed = normalize_inputs([torch.randn(4, 12), torch.randn(20)])
        self.assertEqual(tuple(mixed[0].shape), (4, 12))
        self.assertEqual(tuple(mixed[1].shape), (1, 20))
        with self.assertRaises(ValueError):
            normalize_inputs(torch.randn(8, 16))

    def test_time_and_frequency_return_only_the_horizon(self):
        inputs = torch.randn(2, 3, 16)
        time = self.pipeline.predict(
            inputs, prediction_length=4, task="time", batch_size=2
        )
        self.assertEqual(len(time), 2)
        self.assertEqual(tuple(time[0].shape), (3, self.quantiles, 4))
        self.assertEqual(tuple(time[1].shape), (3, self.quantiles, 4))

        frequency = self.pipeline.predict(
            inputs, prediction_length=2, task="frequency", batch_size=8
        )
        self.assertEqual(tuple(frequency[0].shape), (2, self.quantiles, 16))
        self.assertEqual(tuple(frequency[1].shape), (2, self.quantiles, 16))

        mixed = self.pipeline.predict(
            [torch.randn(2, 12), torch.randn(20)],
            prediction_length=4,
            task="time",
            batch_size=1,
        )
        self.assertEqual(tuple(mixed[0].shape), (2, self.quantiles, 4))
        self.assertEqual(tuple(mixed[1].shape), (1, self.quantiles, 4))

    def test_reconstruction_keeps_length_and_hides_masked_tokens(self):
        spectrum = torch.randn(1, 2, 16)
        visibility = torch.ones(1, 2, 16)
        visibility[:, :, -4:] = 0
        captured = {}
        original = self.model.forward

        def spy(values, input_mask=None, group_ids=None, output_attentions=False):
            captured["mask"] = input_mask.detach().cpu()
            return original(values, input_mask, group_ids, output_attentions)

        self.model.forward = spy
        reconstructed = self.pipeline.predict(
            spectrum, task="reconstruction", mask=visibility
        )
        self.assertEqual(tuple(reconstructed[0].shape), (2, self.quantiles, 16))
        self.assertTrue(torch.all(captured["mask"][:, -4:] == 0))
        self.assertTrue(torch.all(captured["mask"][:, :-4] == 1))

    def test_time_horizon_cannot_exceed_the_model_limit(self):
        with self.assertRaises(ValueError):
            self.pipeline.predict(
                torch.randn(1, 1, 16), prediction_length=32, task="time"
            )


if __name__ == "__main__":
    unittest.main()
