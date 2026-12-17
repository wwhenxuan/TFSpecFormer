import inspect
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.support import tiny_config
from tfsformer.layers import MultiHeadAttention, ReLUAttention, attention_kinds


class AttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = tiny_config()
        self.batch, self.seq = 2, 6
        self.hidden = torch.randn(self.batch, self.seq, self.config.d_model)
        self.positions = torch.arange(self.seq).unsqueeze(0)
        self.blocked = torch.finfo(torch.float32).min

    def test_modules_do_not_depend_on_fla_or_token_ids(self):
        source = Path(inspect.getfile(MultiHeadAttention)).read_text()
        self.assertNotIn("flash_attn", source)
        self.assertNotIn("import fla", source)
        self.assertNotIn("past_key_values", source)
        self.assertNotIn("nn.Conv1d", source)
        for module_cls in (MultiHeadAttention, ReLUAttention):
            self.assertNotIn(
                "input_ids", inspect.signature(module_cls.forward).parameters
            )

    def test_alternate_swaps_axes_each_layer(self):
        self.assertEqual(attention_kinds("alternate", 0), ("mha", "relu"))
        self.assertEqual(attention_kinds("alternate", 1), ("relu", "mha"))
        self.assertEqual(attention_kinds("mha", 1), ("mha", "mha"))
        self.assertEqual(attention_kinds("relu", 0), ("relu", "relu"))
        schedule = ["mha", "relu", "mha", "relu"]
        self.assertEqual(attention_kinds("alternate", 1, schedule), ("relu", "relu"))
        self.assertEqual(attention_kinds("alternate", 0, schedule), ("mha", "mha"))

    def test_headwise_gate_changes_the_output(self):
        module = MultiHeadAttention(self.config, use_rope=False).eval()
        mask = torch.zeros(self.batch, 1, 1, self.seq)
        first = module(self.hidden, mask).hidden_states
        head_dim = self.config.d_kv
        gate_rows = [
            (head + 1) * (head_dim + 1) - 1 for head in range(self.config.num_heads)
        ]
        with torch.no_grad():
            module.q.weight[gate_rows] *= 10
        second = module(self.hidden, mask).hidden_states
        self.assertFalse(torch.allclose(first, second))

    def test_sdpa_matches_eager_on_a_pairwise_mask(self):
        module = MultiHeadAttention(self.config, use_rope=True).eval()
        mask = torch.zeros(self.batch, 1, self.seq, self.seq)
        mask[:, :, :, -1] = self.blocked
        module.config._attn_implementation = "sdpa"
        sdpa_out = module(self.hidden, mask, self.positions).hidden_states
        module.config._attn_implementation = "eager"
        eager_out = module(self.hidden, mask, self.positions).hidden_states
        self.assertTrue(torch.allclose(sdpa_out, eager_out, atol=1e-4, rtol=1e-4))

        module.train()
        module(self.hidden, mask, self.positions).hidden_states.sum().backward()
        self.assertIsNotNone(module.v.weight.grad)
        self.assertTrue(torch.isfinite(module.v.weight.grad).all())

    def test_relu_replaces_softmax_and_honors_both_mask_shapes(self):
        module = ReLUAttention(self.config, use_rope=False).eval()
        time_mask = torch.zeros(self.batch, 1, 1, self.seq)
        time_mask[..., 0] = self.blocked
        time_weights = module(
            self.hidden, time_mask, output_attentions=True
        ).attn_weights
        self.assertTrue(torch.all(time_weights[..., 0] == 0))

        group_mask = torch.zeros(self.batch, 1, self.seq, self.seq)
        group_mask[:, :, 0, 1] = self.blocked
        first = module(self.hidden, group_mask, output_attentions=True)
        self.assertTrue(torch.all(first.attn_weights[:, :, 0, 1] == 0))
        self.assertTrue(
            torch.allclose(
                first.attn_weights.sum(dim=-1),
                torch.ones_like(first.attn_weights.sum(dim=-1)),
                atol=1e-5,
            )
        )

        changed = self.hidden.clone()
        changed[:, 1] += 4
        second = module(changed, group_mask).hidden_states
        self.assertTrue(
            torch.allclose(first.hidden_states[:, 0], second[:, 0], atol=1e-5)
        )

    def test_relu_backward_stays_finite(self):
        module = ReLUAttention(self.config, use_rope=True).train()
        mask = torch.zeros(self.batch, 1, 1, self.seq)
        module(self.hidden, mask, self.positions).hidden_states.sum().backward()
        self.assertIsNotNone(module.v.weight.grad)
        self.assertTrue(torch.isfinite(module.v.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
