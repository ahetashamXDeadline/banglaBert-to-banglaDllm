import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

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


def test_real_electra_mlm_forward_backward():
    config = transformers.ElectraConfig(
        vocab_size=16,
        embedding_size=8,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
    )
    model = transformers.ElectraForMaskedLM(config)
    collator = MaskedDiffusionCollator(TinyTokenizer(), 0.5, 0.5)
    examples = [
        {
            "input_ids": torch.tensor([0, 4, 5, 6, 7, 1]),
            "attention_mask": torch.ones(6, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([0, 8, 9, 10, 11, 1]),
            "attention_mask": torch.ones(6, dtype=torch.long),
        },
    ]
    batch = as_diffusion_batch(collator(examples))
    output = model(**batch.model_inputs())
    assert output.logits.shape == (2, 6, 16)
    loss = diffusion_loss(output.logits, batch, "mdlm")
    assert torch.isfinite(loss)
    loss.backward()
    assert model.electra.encoder.layer[0].attention.self.query.weight.grad is not None
    assert model.generator_lm_head.weight.grad is not None


def test_accelerate_dataloader_can_move_collator_batch():
    accelerate = pytest.importorskip("accelerate")
    config = transformers.ElectraConfig(
        vocab_size=16,
        embedding_size=8,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
    )
    model = transformers.ElectraForMaskedLM(config)
    examples = [{
        "input_ids": torch.tensor([0, 4, 5, 6, 1]),
        "attention_mask": torch.ones(5, dtype=torch.long),
    }]
    loader = torch.utils.data.DataLoader(
        examples,
        batch_size=1,
        collate_fn=MaskedDiffusionCollator(TinyTokenizer(), 0.5, 0.5),
    )
    engine = accelerate.Accelerator(cpu=True)
    model, loader = engine.prepare(model, loader)
    batch = as_diffusion_batch(next(iter(loader)))
    loss = diffusion_loss(model(**batch.model_inputs()).logits, batch, "mdlm")
    engine.backward(loss)
    assert torch.isfinite(loss)
