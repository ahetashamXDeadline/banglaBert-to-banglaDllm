from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from bangla_diffusion.sample import generate  # noqa: E402


class TinyTokenizer:
    mask_token_id = 2
    cls_token_id = 0
    sep_token_id = 1
    pad_token_id = 3
    all_special_ids = [0, 1, 2, 3]

    def __call__(self, text, **kwargs):
        return {"input_ids": [5] if text else []}

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(max_position_embeddings=32)
        self.first_input = None

    def forward(self, input_ids, attention_mask):
        if self.first_input is None:
            self.first_input = input_ids.detach().clone()
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 8, device=input_ids.device)
        logits[..., 4] = 10.0
        return SimpleNamespace(logits=logits)


def test_generation_fills_every_mask():
    result = generate(
        TinyModel(), TinyTokenizer(), length=5, steps=2, temperature=0.0
    )
    assert result == "4 4 4 4 4"


def test_prompt_and_length_limit():
    model = TinyModel()
    model.config.max_position_embeddings = 5
    with pytest.raises(ValueError, match="supports 5"):
        generate(model, TinyTokenizer(), prompt="x", length=4, steps=2)


def test_prompt_is_a_direct_prefix_without_separator_boundary():
    model = TinyModel()
    generate(model, TinyTokenizer(), prompt="x", length=2, steps=1)
    assert model.first_input.tolist() == [[0, 5, 2, 2, 1]]


def test_bad_generation_args():
    with pytest.raises(ValueError, match="positive"):
        generate(TinyModel(), TinyTokenizer(), length=0)
    with pytest.raises(ValueError, match="non-negative"):
        generate(TinyModel(), TinyTokenizer(), temperature=-0.1)


def test_seeded_sampling_is_reproducible_without_global_rng_mutation():
    torch.manual_seed(999)
    before = torch.random.get_rng_state()
    first = generate(
        TinyModel(), TinyTokenizer(), length=5, steps=3, temperature=0.8, seed=5
    )
    after = torch.random.get_rng_state()
    second = generate(
        TinyModel(), TinyTokenizer(), length=5, steps=3, temperature=0.8, seed=5
    )
    assert first == second
    assert torch.equal(before, after)
