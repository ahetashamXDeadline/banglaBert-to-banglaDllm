import json
from pathlib import Path

from bangla_diffusion.phase2_config import load_phase2_config


def test_config_resolves_phase1_sequence_length(tmp_path):
    (tmp_path / "runs" / "base").mkdir(parents=True)
    (tmp_path / "runs" / "base" / "resolved.json").write_text(
        json.dumps({"data": {"sequence_length": 128}}), encoding="utf-8"
    )
    values = {
        "normalization": {},
        "baseline": {
            "global_step": 12000,
            "phase1_resolved_config": "runs/base/resolved.json",
            "protected_checkpoint": "runs/protected",
            "fallback_final_model": "runs/final",
            "load_optimizer_state": False,
        },
        "paths": {},
        "datasets": {},
        "mixture": {"culturax": 0.65, "news": 0.25, "nctb": 0.10},
        "quality": {},
        "deduplication": {},
        "split": {},
        "packing": {"sequence_length": None},
        "curriculum": {
            "stages": [
                {
                    "global_start": 12000,
                    "global_end": 22001,
                    "probabilities": {"random": 0.55, "low": 0.20, "span": 0.10, "suffix": 0.15},
                }
            ]
        },
        "training": {"phase_steps": 10000, "per_device_batch_size": 8, "gradient_accumulation_steps": 16},
        "evaluation": {},
    }
    path = tmp_path / "configs" / "phase2.json"
    path.parent.mkdir()
    values["project_root"] = "."
    path.write_text(json.dumps(values), encoding="utf-8")
    config = load_phase2_config(path)
    assert config.sequence_length == 128
    assert config.effective_batch_size == 128
    assert config.total_token_positions == 163_840_000
