from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path
from typing import Any, TypeVar, get_type_hints


@dataclasses.dataclass
class ModelConfig:
    base_model: str = "csebuetnlp/banglabert_generator"
    revision: str = "6b36cf4fab487a50c1a44d7f12af563c75a9a846"
    trust_remote_code: bool = False
    gradient_checkpointing: bool = False


@dataclasses.dataclass
class DataConfig:
    source: str = "hf"
    dataset_name: str = "wikimedia/wikipedia"
    dataset_config: str | None = "20231101.bn"
    train_split: str = "train"
    validation_split: str | None = None
    text_column: str = "text"
    train_file: str | None = None
    validation_file: str | None = None
    streaming: bool = True
    sequence_length: int = 256
    validation_documents: int = 512
    shuffle_buffer: int = 10_000
    shuffle_seed: int = 42
    normalizer: str = "banglabert"
    min_bengali_fraction: float = 0.25
    add_eos_between_documents: bool = True


@dataclasses.dataclass
class DiffusionConfig:
    schedule: str = "linear"
    min_mask_rate: float = 0.02
    max_mask_rate: float = 1.0
    loss: str = "mdlm"


@dataclasses.dataclass
class TrainingConfig:
    output_dir: str = "runs/banglabert-mdlm"
    stop_file: str = "STOP_TRAINING"
    seed: int = 42
    max_steps: int = 100_000
    max_hours: float = 44.0
    per_device_batch_size: int = 8
    gradient_accumulation_steps: int = 16
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 2_000
    max_grad_norm: float = 1.0
    mixed_precision: str = "bf16"
    # Safest reproducible setting on Windows. Try 2 only if tokenization is slow.
    num_workers: int = 0
    deterministic: bool = True
    log_every: int = 20
    eval_every: int = 1_000
    eval_batches: int = 50
    save_every: int = 1_000
    keep_checkpoints: int = 3
    resume_from: str | None = None


@dataclasses.dataclass
class Config:
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    diffusion: DiffusionConfig = dataclasses.field(default_factory=DiffusionConfig)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig)


T = TypeVar("T")


def _construct(cls: type[T], values: dict[str, Any]) -> T:
    known = {field.name for field in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys in [{cls.__name__}]: {sorted(unknown)}")
    hints = get_type_hints(cls)
    converted: dict[str, Any] = {}
    for key, value in values.items():
        field_type = hints.get(key)
        if dataclasses.is_dataclass(field_type):
            converted[key] = _construct(field_type, value)
        else:
            converted[key] = value
    return cls(**converted)


def load_config(path: str | Path) -> Config:
    with Path(path).open("rb") as handle:
        raw = tomllib.load(handle)
    config = _construct(Config, raw)
    validate_config(config)
    return config


def validate_config(config: Config) -> None:
    d = config.data
    q = config.diffusion
    t = config.training
    if d.source not in {"hf", "text", "jsonl"}:
        raise ValueError("data.source must be one of: hf, text, jsonl")
    if d.source != "hf" and not d.train_file:
        raise ValueError("data.train_file is required for text/jsonl sources")
    if d.sequence_length < 8:
        raise ValueError("data.sequence_length must be at least 8")
    if d.validation_documents < 1:
        raise ValueError("data.validation_documents must be positive")
    if d.shuffle_buffer < 0:
        raise ValueError("data.shuffle_buffer cannot be negative")
    if not 0.0 <= d.min_bengali_fraction <= 1.0:
        raise ValueError("data.min_bengali_fraction must be between 0 and 1")
    if not 0.0 < q.min_mask_rate <= q.max_mask_rate <= 1.0:
        raise ValueError("mask rates must satisfy 0 < min <= max <= 1")
    if q.schedule != "linear":
        raise ValueError("Only the linear absorbing-mask schedule is implemented")
    if q.loss not in {"mdlm", "masked_ce"}:
        raise ValueError("diffusion.loss must be mdlm or masked_ce")
    if t.max_steps < 1 or t.per_device_batch_size < 1:
        raise ValueError("max_steps and per_device_batch_size must be positive")
    if not t.stop_file.strip():
        raise ValueError("training.stop_file cannot be empty")
    if t.max_hours <= 0:
        raise ValueError("training.max_hours must be positive")
    if t.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if t.learning_rate <= 0 or t.max_grad_norm <= 0:
        raise ValueError("learning_rate and max_grad_norm must be positive")
    if t.warmup_steps < 0 or t.warmup_steps >= t.max_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < max_steps")
    if t.num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    if min(t.log_every, t.eval_every, t.eval_batches, t.save_every) < 1:
        raise ValueError("logging/evaluation/checkpoint intervals must be positive")
    if t.keep_checkpoints < 1:
        raise ValueError("keep_checkpoints must be positive")
    if t.mixed_precision not in {"no", "fp16", "bf16"}:
        raise ValueError("training.mixed_precision must be no, fp16, or bf16")
