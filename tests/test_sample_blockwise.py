from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from bangla_diffusion.sample_blockwise import (
    append_mask_block,
    generate_blockwise_from_prefix_ids,
)


SAMPLE_SHA256 = "8123fd3812c9023e412a8d03e20878a60e698adc0fc842866d2b4e85b0d7a8bf"


class FakeTokenizer:
    cls_token_id = 0
    sep_token_id = 1
    mask_token_id = 2
    pad_token_id = 3

    def decode(self, ids, **kwargs):
        pieces = {4: "বাংলা", 5: "##র", 6: "ভাষা", 7: "ভালো"}
        text = " ".join(pieces.get(token, str(token)) for token in ids)
        return text.replace(" ##", "")


class FakeModel(torch.nn.Module):
    def __init__(self, predictions: list[int] | None = None):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(max_position_embeddings=32)
        self.predictions = predictions or [4, 5, 6, 7]
        self.calls = 0
        self._block_starts: dict[int, int] = {}

    def forward(self, input_ids, attention_mask):
        self.calls += 1
        batch, length = input_ids.shape
        logits = torch.full((batch, length, 8), -20.0, device=input_ids.device)
        mask_positions = input_ids[0].eq(2).nonzero(as_tuple=False).flatten().tolist()
        if mask_positions:
            start = self._block_starts.setdefault(length, mask_positions[0])
            for position in mask_positions:
                offset = position - start
                logits[0, position, self.predictions[offset % len(self.predictions)]] = 20.0
        return SimpleNamespace(logits=logits)


class BlockwiseSamplerTests(unittest.TestCase):
    def test_baseline_sampler_is_untouched(self):
        sample = Path(__file__).parents[1] / "src" / "bangla_diffusion" / "sample.py"
        self.assertEqual(hashlib.sha256(sample.read_bytes()).hexdigest(), SAMPLE_SHA256)

    def test_append_exact_masks_without_mutating_context(self):
        context = [0, 4, 5]
        result = append_mask_block(context, 2, 6)
        self.assertEqual(context, [0, 4, 5])
        self.assertEqual(result[-6:], [2] * 6)

    def test_committed_tokens_stay_fixed_and_nfe_is_exact(self):
        model = FakeModel()
        result = generate_blockwise_from_prefix_ids(
            model, FakeTokenizer(), [7], block_size=2, blocks=2, steps_per_block=2,
            max_tokens=4, temperature=0,
        )
        self.assertEqual(result.prompt_token_ids, [7])
        self.assertEqual(result.blocks[0], [4, 5])
        self.assertEqual(result.generated_token_count, 4)
        self.assertEqual(result.nfe, 4)
        self.assertEqual(model.calls, 4)

    def test_max_tokens_truncates_final_block(self):
        result = generate_blockwise_from_prefix_ids(
            FakeModel(), FakeTokenizer(), [], block_size=4, blocks=3,
            steps_per_block=2, max_tokens=5,
        )
        self.assertEqual([len(block) for block in result.blocks], [4, 1])
        self.assertEqual(result.generated_token_count, 5)
        self.assertEqual(result.termination_reason, "max_tokens")

    def test_forbidden_special_tokens_are_not_generated(self):
        result = generate_blockwise_from_prefix_ids(
            FakeModel([0, 2, 3]), FakeTokenizer(), [], block_size=3, blocks=1,
            steps_per_block=1,
        )
        self.assertTrue(set(result.generated_token_ids).isdisjoint({0, 2, 3}))

    def test_sep_terminates_and_sets_eos_index(self):
        result = generate_blockwise_from_prefix_ids(
            FakeModel([4, 1, 6]), FakeTokenizer(), [], block_size=3, blocks=4,
            steps_per_block=1,
        )
        self.assertEqual(result.generated_token_ids, [4])
        self.assertEqual(result.raw_generation_token_ids, [4, 1])
        self.assertTrue(result.terminated)
        self.assertEqual(result.termination_reason, "sep")
        self.assertEqual(result.eos_index, 1)
        self.assertEqual(result.nfe, 1)

    def test_wordpiece_decode_is_readable(self):
        result = generate_blockwise_from_prefix_ids(
            FakeModel([4, 5]), FakeTokenizer(), [], block_size=2, blocks=1,
            steps_per_block=1,
        )
        self.assertEqual(result.text, "বাংলার")
        self.assertNotIn("##", result.text)

    def test_cpu_inference_and_position_limit(self):
        model = FakeModel()
        model.config.max_position_embeddings = 5
        result = generate_blockwise_from_prefix_ids(
            model, FakeTokenizer(), [7], block_size=10, blocks=2,
            steps_per_block=1, max_tokens=10,
        )
        self.assertEqual(result.generated_token_count, 2)
        self.assertEqual(next(model.parameters()).device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
