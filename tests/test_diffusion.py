import math

import pytest

torch = pytest.importorskip("torch")

from bangla_diffusion.diffusion import (  # noqa: E402
    MaskedDiffusionCollator,
    as_diffusion_batch,
    diffusion_loss,
)


class TinyTokenizer:
    mask_token_id = 2
    cls_token_id = 0
    sep_token_id = 1
    pad_token_id = 3
    all_special_ids = [0, 1, 2, 3]


def test_collator_corrupts_only_content_and_preserves_targets():
    tokenizer = TinyTokenizer()
    collator = MaskedDiffusionCollator(tokenizer, 1.0, 1.0)
    clean = torch.tensor([0, 4, 5, 6, 1, 3])
    batch = as_diffusion_batch(collator(
        [{"input_ids": clean, "attention_mask": torch.tensor([1, 1, 1, 1, 1, 0])}]
    ))
    assert batch.input_ids.tolist() == [[0, 2, 2, 2, 1, 3]]
    assert batch.labels.tolist() == [[-100, 4, 5, 6, -100, -100]]
    assert torch.equal(batch.clean_input_ids[0], clean)


def test_zero_mask_batch_is_unbiased_and_backward_safe():
    collator = MaskedDiffusionCollator(TinyTokenizer(), 1e-8, 1e-8, seed=7)
    example = {
        "input_ids": torch.tensor([0, 4, 5, 1]),
        "attention_mask": torch.ones(4, dtype=torch.long),
    }
    batch = as_diffusion_batch(collator([example]))
    assert batch.labels.ne(-100).sum().item() == 0
    logits = torch.zeros(1, 4, 8, requires_grad=True)
    loss = diffusion_loss(logits, batch, "mdlm")
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.abs().sum().item() == 0.0


def test_collator_reset_repeats_validation_corruption():
    collator = MaskedDiffusionCollator(TinyTokenizer(), 0.5, 0.5, seed=123)
    examples = [{
        "input_ids": torch.tensor([0, 4, 5, 6, 7, 1]),
        "attention_mask": torch.ones(6, dtype=torch.long),
    }]
    first = as_diffusion_batch(collator(examples))
    collator.reset()
    second = as_diffusion_batch(collator(examples))
    assert torch.equal(first.input_ids, second.input_ids)
    assert torch.equal(first.mask_rates, second.mask_rates)


def test_collator_rng_state_roundtrip():
    collator = MaskedDiffusionCollator(TinyTokenizer(), 0.2, 0.8, seed=123)
    examples = [{
        "input_ids": torch.tensor([0, 4, 5, 6, 7, 1]),
        "attention_mask": torch.ones(6, dtype=torch.long),
    }]
    collator(examples)
    state = collator.state_dict()
    expected = as_diffusion_batch(collator(examples))
    collator.load_state_dict(state)
    actual = as_diffusion_batch(collator(examples))
    assert torch.equal(expected.input_ids, actual.input_ids)
    assert torch.equal(expected.mask_rates, actual.mask_rates)


def test_masked_ce_of_uniform_logits_is_log_vocab():
    collator = MaskedDiffusionCollator(TinyTokenizer(), 1.0, 1.0)
    batch = as_diffusion_batch(collator(
        [{
            "input_ids": torch.tensor([0, 4, 5, 1]),
            "attention_mask": torch.ones(4, dtype=torch.long),
        }]
    ))
    vocab_size = 8
    logits = torch.zeros(1, 4, vocab_size)
    loss = diffusion_loss(logits, batch, "masked_ce")
    assert loss.item() == pytest.approx(math.log(vocab_size))


def test_unknown_loss_fails():
    collator = MaskedDiffusionCollator(TinyTokenizer(), 1.0, 1.0)
    batch = as_diffusion_batch(collator(
        [{
            "input_ids": torch.tensor([0, 4, 1]),
            "attention_mask": torch.ones(3, dtype=torch.long),
        }]
    ))
    with pytest.raises(ValueError, match="Unknown objective"):
        diffusion_loss(torch.zeros(1, 3, 8), batch, "wrong")


def test_bfloat16_extreme_logits_loss_is_finite():
    collator = MaskedDiffusionCollator(TinyTokenizer(), 1.0, 1.0)
    batch = as_diffusion_batch(collator([{
        "input_ids": torch.tensor([0, 4, 5, 1]),
        "attention_mask": torch.ones(4, dtype=torch.long),
    }]))
    logits = torch.full((1, 4, 8), -1000.0, dtype=torch.bfloat16)
    logits[..., 4] = 1000.0
    assert torch.isfinite(diffusion_loss(logits, batch, "mdlm"))
