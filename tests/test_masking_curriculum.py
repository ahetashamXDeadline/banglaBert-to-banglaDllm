import json
from types import SimpleNamespace

import torch

from bangla_diffusion.masking_curriculum import MODE_TO_ID, Phase2MaskingCurriculum
from bangla_diffusion.phase2_config import load_phase2_config


class TinyTokenizer:
    cls_token_id = 0
    sep_token_id = 1
    mask_token_id = 2
    pad_token_id = 3
    unk_token_id = 4
    all_special_ids = [0, 1, 2, 3]


def make_config(tmp_path, suffix_probability=1.0):
    values = {
        "project_root": ".",
        "normalization": {},
        "baseline": {"global_step": 12000, "phase1_resolved_config": "unused", "protected_checkpoint": "p", "fallback_final_model": "f", "load_optimizer_state": False},
        "paths": {}, "datasets": {},
        "mixture": {"culturax": 0.65, "news": 0.25, "nctb": 0.10},
        "quality": {}, "deduplication": {}, "split": {},
        "packing": {"sequence_length": 16},
        "curriculum": {
            "random_mask_min_rate": 0.02, "random_mask_max_rate": 1.0,
            "low_mask_counts": [1,2,3,4], "low_mask_probabilities": [0.45,0.3,0.15,0.1],
            "stages": [{
                "global_start": 12000, "global_end": 22001,
                "probabilities": {"random": 1.0-suffix_probability, "low": 0.0, "span": 0.0, "suffix": suffix_probability},
                "span_min": 2, "span_max": 4, "suffix_min": 2, "suffix_max": 2
            }]
        },
        "training": {"phase_steps": 10000, "per_device_batch_size": 1, "gradient_accumulation_steps": 1},
        "evaluation": {},
    }
    path = tmp_path / "configs" / "c.json"
    path.parent.mkdir()
    path.write_text(json.dumps(values), encoding="utf-8")
    return load_phase2_config(path)


def test_suffix_mode_supervises_sep(tmp_path):
    curriculum = Phase2MaskingCurriculum(TinyTokenizer(), make_config(tmp_path), 7)
    batch = {
        "input_ids": torch.tensor([[0, 5, 6, 7, 8, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
        "segment_ids": torch.tensor([[0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
        "source_id": torch.tensor([0]),
        "nonpad_tokens": torch.tensor([6]),
    }
    result = curriculum(batch, 20000)
    assert result.mode_ids.item() == MODE_TO_ID["suffix"]
    assert result.labels[0, 5].item() == TinyTokenizer.sep_token_id
    assert result.input_ids[0, 5].item() == TinyTokenizer.mask_token_id
    assert result.labels.ne(-100).sum().item() == 3
