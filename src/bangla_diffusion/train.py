from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from .config import Config, load_config
from .data import make_datasets
from .diffusion import (
    MaskedDiffusionCollator,
    as_diffusion_batch,
    diffusion_loss,
    masked_accuracy,
)
from .model import load_banglabert_mlm, save_conversion_report


def _optimizer(model: torch.nn.Module, config: Config) -> AdamW:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        target = (
            no_decay
            if name.endswith("bias")
            or parameter.ndim == 1
            or "layernorm" in name.lower()
            else decay
        )
        target.append(parameter)
    return AdamW(
        [
            {"params": decay, "weight_decay": config.training.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.training.learning_rate,
        betas=(0.9, 0.98),
        eps=1e-6,
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    accelerator: Accelerator,
    objective: str,
    max_batches: int,
    collator: MaskedDiffusionCollator | None = None,
) -> dict[str, float]:
    model.eval()
    if collator is not None:
        collator.reset()
    loss_sum = torch.zeros((), device=accelerator.device)
    correct_sum = torch.zeros((), device=accelerator.device, dtype=torch.long)
    token_sum = torch.zeros((), device=accelerator.device, dtype=torch.long)
    eligible_sum = torch.zeros((), device=accelerator.device, dtype=torch.long)
    batches = 0
    for batch in loader:
        batch = as_diffusion_batch(batch)
        output = model(**batch.model_inputs())
        eligible = batch.eligible_mask.sum()
        loss_sum += diffusion_loss(output.logits, batch, objective) * eligible
        eligible_sum += eligible
        correct, total = masked_accuracy(output.logits, batch.labels)
        correct_sum += correct
        token_sum += total
        batches += 1
        if batches >= max_batches:
            break
    if batches == 0:
        raise RuntimeError("Validation produced zero batches; check the data filters")

    values = torch.stack(
        [
            loss_sum,
            correct_sum.float(),
            token_sum.float(),
            eligible_sum.float(),
            torch.tensor(float(batches), device=accelerator.device),
        ]
    )
    values = accelerator.reduce(values, reduction="sum")
    metrics = {
        "validation_loss": (values[0] / values[3].clamp_min(1)).item(),
        "validation_accuracy": (values[1] / values[2].clamp_min(1)).item(),
    }
    model.train()
    return metrics


def _checkpoint_paths(output_dir: Path) -> list[Path]:
    paths = [path for path in output_dir.glob("step-*") if path.is_dir()]
    return sorted(paths, key=lambda path: int(path.name.split("-")[-1]))


def _resolved_config(config: Config) -> dict[str, dict]:
    return {
        section: vars(getattr(config, section)).copy()
        for section in ("model", "data", "diffusion", "training")
    }


def _verify_resume_config(config: Config, output_dir: Path) -> None:
    path = output_dir / "resolved_config.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot safely resume: original resolved config is missing at {path}"
        )
    original = json.loads(path.read_text(encoding="utf-8"))
    current = _resolved_config(config)
    original["training"]["resume_from"] = None
    current["training"]["resume_from"] = None
    if original != current:
        changed = [
            section
            for section in current
            if original.get(section) != current.get(section)
        ]
        raise ValueError(
            "Resume config differs from the original run in sections "
            f"{changed}. Use the original config and only add resume_from."
        )


def _model_card(config: Config, completed_steps: int) -> str:
    return f"""---
language:
- bn
license: cc-by-nc-sa-4.0
library_name: transformers
pipeline_tag: fill-mask
base_model: {config.model.base_model}
tags:
- masked-diffusion
- diffusion-language-model
- bangla
- bengali
- electra
---

# BanglaBERT Masked-Diffusion Language Model

This checkpoint adapts `{config.model.base_model}` into an absorbing-mask
discrete diffusion language model. It was trained for {completed_steps:,}
optimizer updates with sequence length {config.data.sequence_length}, dynamic
mask rates from {config.diffusion.min_mask_rate} to
{config.diffusion.max_mask_rate}, and the `{config.diffusion.loss}` objective.

This is a small academic project checkpoint, not a production assistant. Use
the sampler included in the accompanying project rather than the standard
one-pass fill-mask pipeline for free-form generation.

## Intended use

Non-commercial Bangla masked-diffusion research and demonstration. Review the
upstream BanglaBERT and normalizer licenses before reuse or redistribution.

## Limitations

Generation has a fixed token budget, factual accuracy is not guaranteed, and
the model can reproduce biases or errors from its training data. The default
training corpus is Bangla Wikipedia.
"""


def save_checkpoint(
    accelerator: Accelerator,
    model: torch.nn.Module,
    tokenizer,
    output_dir: Path,
    step: int,
    keep: int,
    elapsed_seconds: float,
    data_epoch: int,
    micro_batches_in_epoch: int,
) -> None:
    checkpoint = output_dir / f"step-{step}"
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
        (checkpoint / "trainer_state.json").write_text(
            json.dumps(
                {
                    "completed_steps": step,
                    "elapsed_training_seconds": elapsed_seconds,
                    "data_epoch": data_epoch,
                    "micro_batches_in_epoch": micro_batches_in_epoch,
                    "resume_note": (
                        "Model, optimizer, scheduler, scaler and RNG are restored. "
                        "The streaming dataset restarts because packed iterable "
                        "cursor state is not serializable."
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        old = _checkpoint_paths(output_dir)[:-keep] if keep > 0 else []
        for path in old:
            shutil.rmtree(path)
    accelerator.wait_for_everyone()


def train(config: Config) -> None:
    if config.training.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    accelerator = Accelerator(
        mixed_precision=config.training.mixed_precision,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
    )
    set_seed(
        config.training.seed,
        device_specific=False,
        deterministic=config.training.deterministic,
    )
    output_dir = Path(config.training.output_dir)
    stop_file = Path(config.training.stop_file)
    if stop_file.exists():
        raise RuntimeError(
            f"Stop file already exists: {stop_file}. Delete it before starting "
            "or resuming training."
        )
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model, conversion_report = load_banglabert_mlm(
        config.model.base_model,
        revision=config.model.revision,
        trust_remote_code=config.model.trust_remote_code,
    )
    if accelerator.is_main_process:
        save_conversion_report(conversion_report, output_dir)
        if config.training.resume_from:
            _verify_resume_config(config, output_dir)
        else:
            (output_dir / "resolved_config.json").write_text(
                json.dumps(_resolved_config(config), indent=2, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )

    if config.model.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    train_data, validation_data = make_datasets(config.data, tokenizer)
    train_collator = MaskedDiffusionCollator(
        tokenizer,
        config.diffusion.min_mask_rate,
        config.diffusion.max_mask_rate,
        seed=config.training.seed,
    )
    validation_collator = MaskedDiffusionCollator(
        tokenizer,
        config.diffusion.min_mask_rate,
        config.diffusion.max_mask_rate,
        seed=config.training.seed + 1,
    )
    accelerator.register_for_checkpointing(train_collator)
    loader_options = {
        "batch_size": config.training.per_device_batch_size,
        "num_workers": config.training.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": config.training.num_workers > 0,
    }
    train_loader = DataLoader(
        train_data, collate_fn=train_collator, drop_last=True, **loader_options
    )
    validation_loader = DataLoader(
        validation_data,
        collate_fn=validation_collator,
        drop_last=False,
        **loader_options,
    )

    optimizer = _optimizer(model, config)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.training.warmup_steps,
        num_training_steps=config.training.max_steps,
    )
    model, optimizer, train_loader, validation_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, validation_loader, scheduler
    )
    completed_steps = 0
    previous_elapsed_seconds = 0.0
    saved_data_epoch = 0
    saved_micro_batches = 0
    resume = config.training.resume_from
    if resume:
        accelerator.load_state(resume)
        state_path = Path(resume) / "trainer_state.json"
        if not state_path.exists():
            raise FileNotFoundError(
                f"Resume checkpoint lacks required trainer state: {state_path}"
            )
        saved_state = json.loads(state_path.read_text())
        completed_steps = saved_state["completed_steps"]
        previous_elapsed_seconds = saved_state.get(
            "elapsed_training_seconds", 0.0
        )
        saved_data_epoch = saved_state.get("data_epoch", 0)
        saved_micro_batches = saved_state.get("micro_batches_in_epoch", 0)
        accelerator.print(
            f"Resumed optimizer/model/scheduler/RNG state at step {completed_steps}. "
            f"The streaming packed-data iterator restarts (saved epoch "
            f"{saved_data_epoch}, micro-batch {saved_micro_batches}); see "
            "trainer_state.json."
        )

    accelerator.print(
        f"Training {type(accelerator.unwrap_model(model)).__name__} on "
        f"{accelerator.device}; effective batch = "
        f"{config.training.per_device_batch_size * config.training.gradient_accumulation_steps * accelerator.num_processes}"
    )
    model.train()
    optimizer.zero_grad()
    running_loss = 0.0
    running_updates = 0
    accumulation_loss = torch.zeros((), device=accelerator.device)
    accumulation_micro_batches = 0
    start = time.monotonic()
    training_started = start
    stopped = False
    data_epoch = saved_data_epoch
    micro_batches_in_epoch = 0

    while completed_steps < config.training.max_steps and not stopped:
        batches_seen = 0
        for batch in train_loader:
            batches_seen += 1
            micro_batches_in_epoch += 1
            batch = as_diffusion_batch(batch)
            with accelerator.accumulate(model):
                output = model(**batch.model_inputs())
                loss = diffusion_loss(output.logits, batch, config.diffusion.loss)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        model.parameters(), config.training.max_grad_norm
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            accumulation_loss += loss.detach().float()
            accumulation_micro_batches += 1
            if not accelerator.sync_gradients:
                continue
            completed_steps += 1
            local_mean = accumulation_loss / max(accumulation_micro_batches, 1)
            mean_loss = accelerator.reduce(local_mean, reduction="mean").item()
            accumulation_loss.zero_()
            accumulation_micro_batches = 0
            if not math.isfinite(mean_loss):
                raise FloatingPointError(f"Non-finite loss at step {completed_steps}")
            running_loss += mean_loss
            running_updates += 1

            if completed_steps % config.training.log_every == 0:
                elapsed = max(time.monotonic() - start, 1e-6)
                memory = ""
                if torch.cuda.is_available():
                    memory = (
                        f" vram_peak={torch.cuda.max_memory_allocated() / 1024**3:.2f}GiB"
                        f" reserved={torch.cuda.max_memory_reserved() / 1024**3:.2f}GiB"
                    )
                accelerator.print(
                    f"step={completed_steps} loss={running_loss / running_updates:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.3e} "
                    f"updates/s={running_updates / elapsed:.2f}{memory}"
                )
                running_loss = 0.0
                running_updates = 0
                start = time.monotonic()

            if completed_steps % config.training.eval_every == 0:
                metrics = evaluate(
                    model,
                    validation_loader,
                    accelerator,
                    config.diffusion.loss,
                    config.training.eval_batches,
                    validation_collator,
                )
                accelerator.print(
                    f"step={completed_steps} val_loss={metrics['validation_loss']:.4f} "
                    f"val_masked_accuracy={metrics['validation_accuracy']:.4f}"
                )

            if completed_steps % config.training.save_every == 0:
                total_elapsed_seconds = previous_elapsed_seconds + (
                    time.monotonic() - training_started
                )
                save_checkpoint(
                    accelerator,
                    model,
                    tokenizer,
                    output_dir,
                    completed_steps,
                    config.training.keep_checkpoints,
                    total_elapsed_seconds,
                    data_epoch,
                    micro_batches_in_epoch,
                )
            total_elapsed_seconds = previous_elapsed_seconds + (
                time.monotonic() - training_started
            )
            if stop_file.exists():
                accelerator.print(
                    f"Detected {stop_file}; saving step {completed_steps} and "
                    "stopping cleanly."
                )
                if completed_steps % config.training.save_every != 0:
                    save_checkpoint(
                        accelerator,
                        model,
                        tokenizer,
                        output_dir,
                        completed_steps,
                        config.training.keep_checkpoints,
                        total_elapsed_seconds,
                        data_epoch,
                        micro_batches_in_epoch,
                    )
                stopped = True
                break
            elapsed_hours = total_elapsed_seconds / 3600
            if elapsed_hours >= config.training.max_hours:
                accelerator.print(
                    f"Reached max_hours={config.training.max_hours:.1f} at "
                    f"step {completed_steps}; saving and stopping cleanly."
                )
                if completed_steps % config.training.save_every != 0:
                    save_checkpoint(
                        accelerator,
                        model,
                        tokenizer,
                        output_dir,
                        completed_steps,
                        config.training.keep_checkpoints,
                        total_elapsed_seconds,
                        data_epoch,
                        micro_batches_in_epoch,
                    )
                stopped = True
                break
            if completed_steps >= config.training.max_steps:
                break

        if batches_seen == 0:
            raise RuntimeError(
                "Training produced zero batches. Check text_column, Bengali filter, "
                "sequence length, and dataset access."
            )
        data_epoch += 1
        micro_batches_in_epoch = 0

    final_dir = output_dir / "final"
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(final_dir, safe_serialization=True)
        tokenizer.save_pretrained(final_dir)
        (final_dir / "README.md").write_text(
            _model_card(config, completed_steps), encoding="utf-8"
        )
    accelerator.wait_for_everyone()
    accelerator.print(f"Finished. Final model: {final_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a TOML config")
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
