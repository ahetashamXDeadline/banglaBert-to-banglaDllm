from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from bangla_diffusion.sample_blockwise_v2 import (
    PredictionHistory,
    QualityConfig,
    evaluate_block_quality,
    generate_quality_first_from_prefix_ids,
    select_risky_positions,
)


class FakeTokenizer:
    cls_token_id, sep_token_id, mask_token_id, pad_token_id = 0, 1, 2, 3

    def decode(self, ids, **kwargs):
        return " ".join(str(token) for token in ids)


class ScriptedModel(torch.nn.Module):
    def __init__(self, scripts: list[list[int]]):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(max_position_embeddings=64)
        self.scripts = scripts
        self.calls = 0

    def forward(self, input_ids, attention_mask):
        script = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        logits = torch.full((*input_ids.shape, 16), -10.0)
        block_positions = input_ids[0].eq(2).nonzero(as_tuple=False).flatten().tolist()
        start = block_positions[0] if block_positions else input_ids.shape[1] - 1 - len(script)
        for position in range(start, input_ids.shape[1] - 1):
            offset = position - start
            logits[0, position, script[offset % len(script)]] = 10.0
        return SimpleNamespace(logits=logits)


def confident_history(tokens: list[int], repeats: int = 3) -> PredictionHistory:
    return PredictionHistory(
        top1=[[token] * repeats for token in tokens],
        confidence=[[0.95] * repeats for _ in tokens],
        entropy=[[0.10] * repeats for _ in tokens],
        margin=[[0.90] * repeats for _ in tokens],
    )


class QualityFirstTests(unittest.TestCase):
    def test_confidence_never_overrides_repetition(self):
        block = [4, 5, 6, 4, 5, 6, 4, 5, 6]
        metrics = evaluate_block_quality([], block, confident_history(block), QualityConfig())
        self.assertFalse(metrics.accepted)
        self.assertGreater(metrics.repeated_3gram_ratio, 0)
        self.assertTrue(any("3-gram" in reason for reason in metrics.rejection_reasons))

    def test_risky_positions_union_uncertainty_instability_repetition(self):
        block = [4, 5, 6, 4, 5, 6]
        history = confident_history(block)
        history.confidence[1][-1] = 0.1
        history.top1[2] = [6, 7, 6, 7]
        metrics = evaluate_block_quality([], block, history, QualityConfig(max_remask_fraction=1.0))
        selected = select_risky_positions(metrics, QualityConfig(max_remask_fraction=1.0))
        self.assertIn(1, selected)
        self.assertIn(2, selected)
        self.assertTrue(any(metrics.token_quality[position].repetition_risk for position in selected))

    def test_previous_committed_block_cannot_change(self):
        model = ScriptedModel([[4, 5], [6, 7]])
        result = generate_quality_first_from_prefix_ids(
            model, FakeTokenizer(), [9], block_size=2, blocks=2, steps_per_block=1,
            quality=QualityConfig(min_mean_confidence=0, min_token_confidence=0,
                                  max_mean_entropy=100, min_mean_margin=0,
                                  max_flip_rate=1, rep3_threshold=1, rep4_threshold=1,
                                  block_overlap_threshold=1),
        )
        self.assertEqual(result.prompt_token_ids, [9])
        self.assertEqual(result.blocks[0], [4, 5])

    def test_refinement_budget_and_nfe_accounting(self):
        model = ScriptedModel([[4, 4, 4]])
        result = generate_quality_first_from_prefix_ids(
            model, FakeTokenizer(), [], block_size=3, blocks=1, steps_per_block=1,
            quality=QualityConfig(min_mean_confidence=1.0, max_refinements=2,
                                  refinement_steps=2, refinement_patience=5,
                                  max_remask_fraction=1.0),
        )
        self.assertLessEqual(result.refinement_count, 2)
        self.assertEqual(result.total_nfe, result.base_nfe + result.refinement_nfe)
        self.assertEqual(result.total_nfe, model.calls)
        self.assertLessEqual(result.refinement_nfe, 4)

    def test_best_candidate_is_not_blindly_last(self):
        model = ScriptedModel([[4, 5, 6], [4, 4, 4], [4, 4, 4]])
        result = generate_quality_first_from_prefix_ids(
            model, FakeTokenizer(), [], block_size=3, blocks=1, steps_per_block=1,
            quality=QualityConfig(min_mean_confidence=1.0, max_refinements=2,
                                  refinement_steps=1, refinement_patience=2,
                                  max_remask_fraction=1.0),
        )
        self.assertEqual(result.blocks[0], [4, 5, 6])
        self.assertEqual(result.diagnostics[0].selected_attempt, 0)


if __name__ == "__main__":
    unittest.main()
