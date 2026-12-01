from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .data_manifest import manifest_hashes
from .masking_curriculum import ID_TO_MODE, CorruptedBatch, Phase2MaskingCurriculum
from .packing_phase2 import ID_TO_SOURCE, PackedShardDataset
from .phase2_config import load_phase2_config, save_resolved_config
from .phase2_loss import phase2_batch_metrics, phase2_loss
from .source_sampler import TokenProportionalBatchSampler


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _package_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in ("transformers", "datasets", "accelerate", "pyarrow", "datasketch"):
        try:
            module = __import__(name)
            result[name] = getattr(module, "__version__", None)
        except ImportError:
            result[name] = None
    return result


def _optimizer(model: torch.nn.Module, settings: dict[str, Any]) -> AdamW:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        target = no_decay if name.endswith("bias") or parameter.ndim == 1 or "layernorm" in name.lower() else decay
        target.append(parameter)
    return AdamW(
        [
            {"params": decay, "weight_decay": float(settings["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(settings["learning_rate"]),
        betas=(float(settings["adam_beta1"]), float(settings["adam_beta2"])),
        eps=float(settings["adam_epsilon"]),
    )


def _scheduler(optimizer, settings: dict[str, Any]) -> LambdaLR:
    warmup = int(settings["warmup_steps"])
    total = int(settings["phase_steps"])
    minimum = float(settings["minimum_learning_rate_ratio"])

    def factor(step: int) -> float:
        if warmup > 0 and step < warmup:
            return max(1e-8, step / warmup)
        progress = (step - warmup) / max(1, total - warmup)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum + (1.0 - minimum) * cosine

    return LambdaLR(optimizer, factor)


def _move(batch: CorruptedBatch, device: torch.device) -> CorruptedBatch:
    return CorruptedBatch(**{
        key: value.to(device)
        for key, value in batch.__dict__.items()
    })


def _checkpoint_state_path(checkpoint: Path) -> Path:
    return checkpoint / "trainer_state.json"


def _load_resume_metadata(resume: Path | None) -> dict[str, Any]:
    if resume is None:
        return {"phase_step": 0, "global_step": None, "elapsed_seconds": 0.0}
    state_path = _checkpoint_state_path(resume)
    if not state_path.exists():
        raise FileNotFoundError(f"Resume checkpoint has no trainer_state.json: {resume}")
    return json.loads(state_path.read_text(encoding="utf-8"))


def _save_checkpoint(
    *,
    accelerator: Accelerator,
    model,
    tokenizer,
    output_dir: Path,
    global_step: int,
    phase_step: int,
    elapsed_seconds: float,
    config,
    sampler: TokenProportionalBatchSampler,
    curriculum: Phase2MaskingCurriculum,
    metrics: dict[str, Any],
) -> Path:
    checkpoint = output_dir / f"step-{global_step}"
    accelerator.save_state(checkpoint)
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(
            checkpoint / "model",
            is_main_process=True,
            save_function=accelerator.save,
            safe_serialization=True,
        )
        tokenizer.save_pretrained(checkpoint / "model")
        state = {
            "global_step": global_step,
            "phase_step": phase_step,
            "elapsed_seconds": elapsed_seconds,
            "config_hash": config.config_hash,
            "source_token_counts": sampler.observed_tokens,
            "source_token_proportions": sampler.observed_proportions(),
            "mask_mode_counts": dict(curriculum.mode_counts),
            "mask_target_counts": dict(curriculum.target_counts),
            "last_metrics": metrics,
            "checkpoint_source": str(config.model_initialization_path()),
            "git_commit": _git_commit(config.root),
            "normalization_version": config.section("normalization")["version"],
            "dataset_manifest_hashes": manifest_hashes([
                config.resolve_path(config.section("paths")["packed"]) / "train_index.json",
                config.resolve_path(config.section("paths")["packed"]) / "validation_index.json",
                config.resolve_path(config.section("paths")["reports"]) / "deduplication_report.json",
                config.resolve_path(config.section("paths")["reports"]) / "split_report.json",
            ]),
        }
        _checkpoint_state_path(checkpoint).write_text(
            json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    accelerator.wait_for_everyone()
    return checkpoint


def train(
    config_path: str | Path,
    *,
    resume: str | Path | None = None,
    stop_after_phase_step: int | None = None,
    verify_resume_only: bool = False,
) -> Path | None:
    config = load_phase2_config(config_path)
    settings = config.section("training")
    output_dir = config.resolve_path(config.section("paths")["run_dir"])
    stop_file = config.resolve_path(config.section("paths")["stop_file"])
    resume_path = Path(resume).resolve() if resume else None
    resume_metadata = _load_resume_metadata(resume_path)
    completed_phase_steps = int(resume_metadata.get("phase_step", 0))
    expected_global = config.baseline_global_step + completed_phase_steps
    if resume_path and int(resume_metadata.get("global_step", -1)) != expected_global:
        raise RuntimeError("Resume checkpoint global_step/phase_step are inconsistent")
    if resume_path and resume_metadata.get("config_hash") != config.config_hash:
        raise RuntimeError("Resume config hash differs from the current Phase-2 config")

    if settings["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    accelerator = Accelerator(
        mixed_precision=settings["mixed_precision"],
        gradient_accumulation_steps=int(settings["gradient_accumulation_steps"]),
    )
    set_seed(int(settings["seed"]), device_specific=False, deterministic=bool(settings["deterministic"]))
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not (output_dir / "resolved_phase2_config.json").exists():
            save_resolved_config(config, output_dir / "resolved_phase2_config.json")
        environment = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "git_commit": _git_commit(config.root),
            "config_hash": config.config_hash,
            "package_versions": _package_versions(),
        }
        (output_dir / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8"
        )
    if stop_file.exists():
        raise RuntimeError(f"Stop file already exists: {stop_file}. Delete it before training.")

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    initial_model = config.model_initialization_path()
    tokenizer = AutoTokenizer.from_pretrained(initial_model)
    model = AutoModelForMaskedLM.from_pretrained(initial_model)
    if len(tokenizer) != int(model.config.vocab_size):
        raise RuntimeError("Tokenizer/model vocabulary mismatch")
    if config.sequence_length > int(model.config.max_position_embeddings):
        raise RuntimeError("Configured sequence length exceeds model position embeddings")

    train_index = config.resolve_path(config.section("paths")["packed"]) / "train_index.json"
    if not train_index.exists():
        raise FileNotFoundError(f"Packed training index is missing: {train_index}")
    dataset = PackedShardDataset(train_index)
    remaining_phase_steps = int(settings["phase_steps"]) - completed_phase_steps
    if stop_after_phase_step is not None:
        if stop_after_phase_step <= completed_phase_steps:
            raise ValueError("stop_after_phase_step must be greater than the resumed phase step")
        remaining_phase_steps = min(remaining_phase_steps, stop_after_phase_step - completed_phase_steps)
    micro_batches = remaining_phase_steps * int(settings["gradient_accumulation_steps"])
    sampler = TokenProportionalBatchSampler(
        source_ids=dataset.source_ids,
        nonpad_tokens=dataset.nonpad_tokens,
        proportions=config.section("mixture"),
        batch_size=int(settings["per_device_batch_size"]),
        num_batches=micro_batches,
        seed=int(settings["seed"]) + 11,
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=int(settings["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )
    curriculum = Phase2MaskingCurriculum(tokenizer, config, int(settings["seed"]) + 29)
    accelerator.register_for_checkpointing(sampler)
    accelerator.register_for_checkpointing(curriculum)
    optimizer = _optimizer(model, settings)
    scheduler = _scheduler(optimizer, settings)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    if resume_path:
        accelerator.load_state(resume_path)
        if verify_resume_only:
            print(f"Resume verification passed: {resume_path}")
            return resume_path
    elif verify_resume_only:
        raise ValueError("--verify-resume-only requires --resume")

    phase_step = completed_phase_steps
    start = time.monotonic()
    previous_elapsed = float(resume_metadata.get("elapsed_seconds", 0.0))
    running = Counter()
    last_metrics: dict[str, Any] = {}
    save_steps = set(int(value) for value in settings["save_phase_steps"])
    last_checkpoint = None

    for clean_batch in loader:
        global_step = config.baseline_global_step + phase_step
        corrupted = _move(curriculum(clean_batch, global_step), accelerator.device)
        with accelerator.accumulate(model):
            outputs = model(**corrupted.model_inputs())
            loss = phase2_loss(outputs.logits, corrupted)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at global step {global_step}: {loss}")
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                gradient_norm = accelerator.clip_grad_norm_(model.parameters(), float(settings["max_grad_norm"]))
            else:
                gradient_norm = torch.tensor(0.0, device=accelerator.device)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        batch_metrics = phase2_batch_metrics(outputs.logits.detach(), corrupted)
        running["loss_sum"] += float(loss.detach().item())
        running["micro_batches"] += 1
        running["top1_correct"] += batch_metrics["top1_correct"]
        running["top5_correct"] += batch_metrics["top5_correct"]
        running["masked_tokens"] += batch_metrics["masked_tokens"]
        for mode_id in corrupted.mode_ids.tolist():
            running[f"mode_{ID_TO_MODE[int(mode_id)]}"] += 1
        for source_id in corrupted.source_ids.tolist():
            running[f"source_{ID_TO_SOURCE[int(source_id)]}"] += 1

        if accelerator.sync_gradients:
            phase_step += 1
            global_step = config.baseline_global_step + phase_step
            if phase_step % int(settings["log_every"]) == 0 and accelerator.is_main_process:
                masked = max(1.0, running["masked_tokens"])
                last_metrics = {
                    "loss": running["loss_sum"] / max(1, running["micro_batches"]),
                    "masked_top1": running["top1_correct"] / masked,
                    "masked_top5": running["top5_correct"] / masked,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "gradient_norm": float(gradient_norm),
                    "source_token_proportions": {
                        ID_TO_SOURCE[key]: value for key, value in sampler.observed_proportions().items()
                    },
                    "mask_mode_counts": dict(curriculum.mode_counts),
                }
                print(json.dumps({"global_step": global_step, "phase_step": phase_step, **last_metrics}, ensure_ascii=False))
                with (output_dir / "training_log.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"global_step": global_step, "phase_step": phase_step, **last_metrics}, ensure_ascii=False) + "\n")
                running = Counter()

            should_save = phase_step in save_steps or stop_file.exists()
            reached_runtime_stop = stop_after_phase_step is not None and phase_step >= stop_after_phase_step
            reached_end = phase_step >= int(settings["phase_steps"])
            if should_save or reached_runtime_stop or reached_end:
                elapsed = previous_elapsed + (time.monotonic() - start)
                last_checkpoint = _save_checkpoint(
                    accelerator=accelerator,
                    model=model,
                    tokenizer=tokenizer,
                    output_dir=output_dir,
                    global_step=global_step,
                    phase_step=phase_step,
                    elapsed_seconds=elapsed,
                    config=config,
                    sampler=sampler,
                    curriculum=curriculum,
                    metrics=last_metrics,
                )
            if stop_file.exists() or reached_runtime_stop or reached_end:
                break

    if last_checkpoint is None:
        elapsed = previous_elapsed + (time.monotonic() - start)
        last_checkpoint = _save_checkpoint(
            accelerator=accelerator,
            model=model,
            tokenizer=tokenizer,
            output_dir=output_dir,
            global_step=config.baseline_global_step + phase_step,
            phase_step=phase_step,
            elapsed_seconds=elapsed,
            config=config,
            sampler=sampler,
            curriculum=curriculum,
            metrics=last_metrics,
        )
    if accelerator.is_main_process:
        print(f"Saved checkpoint: {last_checkpoint}")
    return last_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue BanglaBERT MDLM training with the Phase-2 curriculum")
    parser.add_argument("--config", default="configs/phase2_10k.json")
    parser.add_argument("--resume")
    parser.add_argument("--stop-after-phase-step", type=int)
    parser.add_argument("--verify-resume-only", action="store_true")
    args = parser.parse_args()
    train(
        args.config,
        resume=args.resume,
        stop_after_phase_step=args.stop_after_phase_step,
        verify_resume_only=args.verify_resume_only,
    )


if __name__ == "__main__":
    main()
