from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SOURCE_NAMES = ("culturax", "news", "nctb")
MASK_MODES = ("random", "low", "span", "suffix")


@dataclass(frozen=True)
class ResolvedPhase2Config:
    path: Path
    root: Path
    values: dict[str, Any]
    config_hash: str

    def section(self, name: str) -> dict[str, Any]:
        value = self.values.get(name)
        if not isinstance(value, dict):
            raise KeyError(f"Missing configuration section: {name}")
        return value

    def resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.root / path).resolve()

    @property
    def sequence_length(self) -> int:
        return int(self.section("packing")["sequence_length"])

    @property
    def baseline_global_step(self) -> int:
        return int(self.section("baseline")["global_step"])

    @property
    def phase_steps(self) -> int:
        return int(self.section("training")["phase_steps"])

    @property
    def final_global_step(self) -> int:
        return self.baseline_global_step + self.phase_steps

    @property
    def effective_batch_size(self) -> int:
        training = self.section("training")
        return int(training["per_device_batch_size"]) * int(
            training["gradient_accumulation_steps"]
        )

    @property
    def total_token_positions(self) -> int:
        return self.phase_steps * self.effective_batch_size * self.sequence_length

    def model_initialization_path(self) -> Path:
        baseline = self.section("baseline")
        protected = self.resolve_path(baseline["protected_checkpoint"])
        protected_model = protected / "model"
        if protected_model.is_dir():
            return protected_model
        fallback = self.resolve_path(baseline["fallback_final_model"])
        if fallback.is_dir():
            return fallback
        raise FileNotFoundError(
            "No Phase-1 model was found. Expected either "
            f"{protected_model} or {fallback}. Run protect_phase1_baseline.py first."
        )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_sequence_length(values: dict[str, Any], root: Path) -> None:
    packing = values["packing"]
    configured = packing.get("sequence_length")
    if configured is not None:
        packing["sequence_length"] = int(configured)
        return

    resolved_path = root / values["baseline"]["phase1_resolved_config"]
    if not resolved_path.exists():
        raise FileNotFoundError(
            "packing.sequence_length is null and the Phase-1 resolved config was not "
            f"found at {resolved_path}. Set the exact Phase-1 sequence length in the "
            "Phase-2 JSON instead of guessing."
        )
    original = json.loads(resolved_path.read_text(encoding="utf-8"))
    try:
        packing["sequence_length"] = int(original["data"]["sequence_length"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Could not read data.sequence_length from {resolved_path}"
        ) from error


def _validate_probabilities(values: dict[str, Any]) -> None:
    mixture = values["mixture"]
    if set(mixture) != set(SOURCE_NAMES):
        raise ValueError(f"mixture must contain exactly {SOURCE_NAMES}")
    total = sum(float(mixture[name]) for name in SOURCE_NAMES)
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"Dataset proportions must sum to 1.0, got {total}")
    if any(float(mixture[name]) <= 0 for name in SOURCE_NAMES):
        raise ValueError("Every primary source proportion must be positive")

    stages = values["curriculum"]["stages"]
    previous_end = None
    for stage in stages:
        probs = stage["probabilities"]
        if set(probs) != set(MASK_MODES):
            raise ValueError(f"Every curriculum stage must define {MASK_MODES}")
        p_total = sum(float(probs[name]) for name in MASK_MODES)
        if abs(p_total - 1.0) > 1e-8:
            raise ValueError(f"Masking probabilities must sum to 1.0, got {p_total}")
        start, end = int(stage["global_start"]), int(stage["global_end"])
        if start >= end:
            raise ValueError("Each curriculum stage requires global_start < global_end")
        if previous_end is not None and start != previous_end:
            raise ValueError("Curriculum stages must be contiguous")
        previous_end = end


def _validate(values: dict[str, Any]) -> None:
    required = {
        "normalization",
        "baseline",
        "paths",
        "datasets",
        "mixture",
        "quality",
        "deduplication",
        "split",
        "packing",
        "curriculum",
        "training",
        "evaluation",
    }
    missing = required - set(values)
    if missing:
        raise ValueError(f"Missing Phase-2 config sections: {sorted(missing)}")
    _validate_probabilities(values)

    sequence_length = int(values["packing"]["sequence_length"])
    if sequence_length < 16:
        raise ValueError("sequence_length must be at least 16")
    training = values["training"]
    for key in ("phase_steps", "per_device_batch_size", "gradient_accumulation_steps"):
        if int(training[key]) < 1:
            raise ValueError(f"training.{key} must be positive")
    if values["baseline"].get("load_optimizer_state"):
        raise ValueError(
            "Phase-1 optimizer restoration is intentionally unsupported because the "
            "data pipeline and scheduler changed. Load model weights only and use a "
            "fresh Phase-2 optimizer."
        )


def load_phase2_config(
    path: str | Path,
    *,
    overrides: dict[str, Any] | None = None,
) -> ResolvedPhase2Config:
    config_path = Path(path).resolve()
    values = json.loads(config_path.read_text(encoding="utf-8"))
    if overrides:
        values = _deep_merge(values, overrides)

    root_value = Path(values.get("project_root", "."))
    root = (
        root_value.resolve()
        if root_value.is_absolute()
        else (config_path.parent.parent / root_value).resolve()
    )
    _resolve_sequence_length(values, root)
    _validate(values)

    canonical = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ResolvedPhase2Config(config_path, root, values, digest)


def save_resolved_config(config: ResolvedPhase2Config, destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(config.values)
    payload["resolved"] = {
        "config_hash": config.config_hash,
        "sequence_length": config.sequence_length,
        "effective_batch_size": config.effective_batch_size,
        "total_token_positions": config.total_token_positions,
        "baseline_global_step": config.baseline_global_step,
        "final_global_step": config.final_global_step,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def curriculum_stage(config: ResolvedPhase2Config, global_step: int) -> dict[str, Any]:
    for stage in config.section("curriculum")["stages"]:
        if int(stage["global_start"]) <= global_step < int(stage["global_end"]):
            return stage
    raise ValueError(
        f"Global step {global_step} is outside the configured curriculum range"
    )
