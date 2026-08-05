import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.mark.gpu
def test_cuda_bf16_forward_backward():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable on this audit machine")
    config = transformers.ElectraConfig(
        vocab_size=32,
        embedding_size=16,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
    )
    model = transformers.ElectraForMaskedLM(config).to("cuda", torch.bfloat16)
    ids = torch.randint(0, 32, (2, 16), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        loss = logits.float().square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert model.electra.encoder.layer[0].attention.self.query.weight.grad is not None
