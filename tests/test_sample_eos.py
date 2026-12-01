from types import SimpleNamespace

import torch

from bangla_diffusion.sample import generate, generate_details


class TinyTokenizer:
    cls_token_id = 0
    sep_token_id = 1
    mask_token_id = 2
    pad_token_id = 3
    all_special_ids = [0, 1, 2, 3]

    def __call__(self, text, **kwargs):
        return {"input_ids": [5] if text else []}

    def decode(self, ids, **kwargs):
        return " ".join(str(value) for value in ids)


class EOSModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(max_position_embeddings=32)

    def forward(self, input_ids, attention_mask):
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 8, device=input_ids.device)
        logits[..., 4] = 5.0
        # Make the second generation position strongly prefer SEP.
        mask_positions = input_ids.eq(2).nonzero(as_tuple=False)
        if len(mask_positions) > 1:
            row, position = mask_positions[1].tolist()
            logits[row, position, 1] = 20.0
        return SimpleNamespace(logits=logits)


def test_generation_stops_at_sep():
    result = generate_details(EOSModel(), TinyTokenizer(), prompt="x", length=5, steps=5)
    assert result.terminated is True
    assert result.eos_index is not None
    assert TinyTokenizer.sep_token_id not in result.generated_token_ids
    assert len(result.generated_token_ids) < 5


def test_text_api_remains_backward_compatible():
    assert isinstance(generate(EOSModel(), TinyTokenizer(), length=3, steps=3), str)
