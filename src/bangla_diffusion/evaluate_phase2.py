from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .packing_phase2 import ID_TO_SOURCE, PackedShardDataset
from .phase2_config import load_phase2_config
from .phase2_metrics import mean, repetition_metrics
from .sample import generate_details, generate_details_from_prefix_ids


def _eligible(clean: torch.Tensor, attention: torch.Tensor, tokenizer) -> torch.Tensor:
    mask = attention.bool()
    for token_id in tokenizer.all_special_ids:
        mask &= clean.ne(token_id)
    return mask


def _fixed_targets(
    clean: torch.Tensor,
    attention: torch.Tensor,
    segments: torch.Tensor,
    tokenizer,
    mode: str,
    value: float | int,
    generator: torch.Generator,
) -> torch.Tensor:
    eligible = _eligible(clean, attention, tokenizer)
    targets = torch.zeros_like(eligible)
    for row in range(clean.size(0)):
        positions = eligible[row].nonzero(as_tuple=False).flatten()
        if not len(positions):
            continue
        if mode == "count":
            count = min(int(value), len(positions))
            chosen = positions[torch.randperm(len(positions), generator=generator)[:count]]
            targets[row, chosen] = True
        elif mode == "random":
            selected = torch.rand(eligible[row].shape, generator=generator) < float(value)
            selected &= eligible[row].cpu()
            if not selected.any():
                selected[positions.cpu()[0]] = True
            targets[row] = selected.to(targets.device)
        elif mode == "span":
            length = min(int(value), len(positions))
            valid_segments = []
            for segment in torch.unique(segments[row, positions]).tolist():
                current = ((segments[row] == segment) & eligible[row]).nonzero(as_tuple=False).flatten()
                if len(current) >= length:
                    valid_segments.append(current)
            current = valid_segments[0] if valid_segments else positions
            start = int(torch.randint(0, len(current) - length + 1, (1,), generator=generator).item())
            targets[row, current[start : start + length]] = True
        elif mode == "suffix":
            length = int(value)
            selected = False
            for segment in reversed(torch.unique(segments[row]).tolist()):
                if segment <= 0:
                    continue
                content = ((segments[row] == segment) & eligible[row]).nonzero(as_tuple=False).flatten()
                sep = ((segments[row] == segment) & clean[row].eq(tokenizer.sep_token_id)).nonzero(as_tuple=False).flatten()
                if len(content) >= length and len(sep) == 1:
                    targets[row, content[-length:]] = True
                    targets[row, sep[0]] = True
                    selected = True
                    break
            if not selected:
                chosen = positions[-min(length, len(positions)) :]
                targets[row, chosen] = True
        else:
            raise ValueError(mode)
    return targets


@torch.inference_mode()
def evaluate_reconstruction(model, tokenizer, loader, device, mode, value, seed, max_examples):
    generator = torch.Generator().manual_seed(seed)
    total = correct = top5_correct = exact = examples = 0
    loss_sum = 0.0
    target_counts: Counter[int] = Counter()
    predicted_counts: Counter[int] = Counter()
    true_positive: Counter[int] = Counter()
    for batch in loader:
        clean_cpu = batch["input_ids"]
        attention_cpu = batch["attention_mask"]
        segments_cpu = batch["segment_ids"]
        targets_cpu = _fixed_targets(clean_cpu, attention_cpu, segments_cpu, tokenizer, mode, value, generator)
        noisy_cpu = clean_cpu.clone()
        noisy_cpu[targets_cpu] = tokenizer.mask_token_id
        clean = clean_cpu.to(device)
        attention = attention_cpu.to(device)
        targets = targets_cpu.to(device)
        logits = model(input_ids=noisy_cpu.to(device), attention_mask=attention).logits.float()
        token_losses = F.cross_entropy(logits.transpose(1, 2), clean, reduction="none")
        prediction = logits.argmax(dim=-1)
        top5 = logits.topk(min(5, logits.size(-1)), dim=-1).indices
        for row in range(clean.size(0)):
            row_targets = targets[row]
            count = int(row_targets.sum().item())
            if count == 0:
                continue
            row_true = clean[row, row_targets]
            row_pred = prediction[row, row_targets]
            total += count
            correct += int(row_true.eq(row_pred).sum().item())
            top5_correct += int(top5[row, row_targets].eq(row_true[:, None]).any(dim=-1).sum().item())
            exact += int(torch.equal(row_true, row_pred))
            loss_sum += float(token_losses[row, row_targets].sum().item())
            examples += 1
            for truth, pred in zip(row_true.tolist(), row_pred.tolist()):
                target_counts[truth] += 1
                predicted_counts[pred] += 1
                if truth == pred:
                    true_positive[truth] += 1
            if examples >= max_examples:
                break
        if examples >= max_examples:
            break
    f1_values = []
    for token_id in target_counts:
        tp = true_positive[token_id]
        fp = predicted_counts[token_id] - tp
        fn = target_counts[token_id] - tp
        denominator = 2 * tp + fp + fn
        f1_values.append((2 * tp / denominator) if denominator else 0.0)
    return {
        "examples": examples,
        "masked_tokens": total,
        "top1_accuracy": correct / max(1, total),
        "top5_accuracy": top5_correct / max(1, total),
        "exact_match": exact / max(1, examples),
        "macro_token_f1": mean(f1_values),
        "cross_entropy": loss_sum / max(1, total),
    }


def _source_subset(dataset: PackedShardDataset, source_id: int) -> Subset:
    indices = (dataset.source_ids == source_id).nonzero()[0].tolist()
    return Subset(dataset, indices)


@torch.inference_mode()
def evaluate_continuation(model, tokenizer, dataset, device, lengths, seed, max_examples):
    results = {}
    generator = torch.Generator().manual_seed(seed)
    for requested in lengths:
        totals = Counter()
        token_correct = 0
        qualitative = []
        for index in range(len(dataset)):
            example = dataset[index]
            clean = example["input_ids"]
            segments = example["segment_ids"]
            selected = None
            for segment in reversed(torch.unique(segments).tolist()):
                if segment <= 0:
                    continue
                positions = (segments == segment).nonzero(as_tuple=False).flatten()
                content = positions[clean[positions].ne(tokenizer.sep_token_id)]
                sep = positions[clean[positions].eq(tokenizer.sep_token_id)]
                if len(content) > requested and len(sep) == 1:
                    selected = (content, int(sep[0].item()))
                    break
            if selected is None:
                continue
            content, _ = selected
            prefix_positions = content[:-requested]
            target_positions = content[-requested:]
            prefix_ids = clean[prefix_positions].tolist()
            target_ids = clean[target_positions].tolist()
            result = generate_details_from_prefix_ids(
                model,
                tokenizer,
                prefix_ids,
                length=requested + 8,
                steps=requested + 8,
                temperature=0.0,
                top_k=50,
                seed=seed + index,
            )
            generated = result.generated_token_ids[:requested]
            token_correct += sum(a == b for a, b in zip(generated, target_ids))
            totals["target_tokens"] += requested
            totals["examples"] += 1
            totals["exact"] += int(generated == target_ids)
            totals["produced_sep"] += int(result.terminated)
            totals["correct_termination"] += int(result.terminated and result.eos_index == requested)
            totals["premature"] += int(result.terminated and (result.eos_index or 0) < requested)
            totals["failed_to_terminate"] += int(not result.terminated)
            totals["generated_length"] += len(result.generated_token_ids)
            if len(qualitative) < 10:
                qualitative.append({
                    "prefix": tokenizer.decode(prefix_ids, skip_special_tokens=True),
                    "target": tokenizer.decode(target_ids, skip_special_tokens=True),
                    "generated": result.text,
                    "terminated": result.terminated,
                    "eos_index": result.eos_index,
                })
            if totals["examples"] >= max_examples:
                break
        examples = max(1, totals["examples"])
        results[str(requested)] = {
            "examples": totals["examples"],
            "suffix_token_accuracy": token_correct / max(1, totals["target_tokens"]),
            "suffix_exact_match": totals["exact"] / examples,
            "mean_generated_length": totals["generated_length"] / examples,
            "sep_production_rate": totals["produced_sep"] / examples,
            "correct_termination_rate": totals["correct_termination"] / examples,
            "premature_termination_rate": totals["premature"] / examples,
            "failure_to_terminate_rate": totals["failed_to_terminate"] / examples,
            "qualitative": qualitative,
        }
    return results


@torch.inference_mode()
def evaluate_generation(model, tokenizer, config):
    from .normalization import get_normalizer

    settings = config.section("evaluation")
    normalize = get_normalizer(config.section("normalization")["name"])
    outputs = []
    for raw_prompt in settings["generation_prompts"]:
        prompt = normalize(raw_prompt)
        for seed in settings["generation_seeds"]:
            result = generate_details(
                model,
                tokenizer,
                prompt=prompt,
                length=int(settings["generation_length"]),
                steps=int(settings["generation_steps"]),
                temperature=float(settings["temperature"]),
                top_k=int(settings["top_k"]),
                seed=int(seed),
            )
            outputs.append({
                "prompt": prompt,
                "seed": seed,
                "text": result.text,
                "terminated": result.terminated,
                "eos_index": result.eos_index,
                **repetition_metrics(result.generated_token_ids),
            })
    return {
        "outputs": outputs,
        "loop_generation_rate": mean(float(item["consecutive_loop"]) for item in outputs),
        "sep_production_rate": mean(float(item["terminated"]) for item in outputs),
        "mean_distinct_2": mean(float(item["distinct_2"]) for item in outputs),
        "mean_repeated_3gram_ratio": mean(float(item["repeated_3gram_ratio"]) for item in outputs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Phase-2 Bangla MDLM checkpoint")
    parser.add_argument("--config", default="configs/phase2_10k.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    config = load_phase2_config(args.config)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    index = config.resolve_path(config.section("paths")["packed"]) / "validation_index.json"
    dataset = PackedShardDataset(index)
    settings = config.section("evaluation")
    report: dict[str, Any] = {"model": str(Path(args.model).resolve()), "domains": {}, "reconstruction": {}}
    batch_size = int(config.section("training")["per_device_batch_size"])
    for source_id, source_name in ID_TO_SOURCE.items():
        subset = _source_subset(dataset, source_id)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
        report["domains"][source_name] = evaluate_reconstruction(
            model, tokenizer, loader, device, "random", 0.50, int(settings["seed"]), int(settings["maximum_examples_per_test"])
        )
    phase1_index_value = settings.get("phase1_validation_packed_index")
    if phase1_index_value:
        phase1_index = config.resolve_path(phase1_index_value)
        if phase1_index.exists():
            phase1_dataset = PackedShardDataset(phase1_index)
            phase1_loader = DataLoader(phase1_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            report["domains"]["phase1_original"] = evaluate_reconstruction(
                model, tokenizer, phase1_loader, device, "random", 0.50, int(settings["seed"]) + 999, int(settings["maximum_examples_per_test"])
            )
        else:
            report["domains"]["phase1_original"] = {"skipped": f"missing {phase1_index}"}
    else:
        report["domains"]["phase1_original"] = {"skipped": "phase1_validation_packed_index is not configured"}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for count in settings["mask_counts"]:
        report["reconstruction"][f"count_{count}"] = evaluate_reconstruction(
            model, tokenizer, loader, device, "count", count, int(settings["seed"]) + count, int(settings["maximum_examples_per_test"])
        )
    for length in settings["span_lengths"]:
        report["reconstruction"][f"span_{length}"] = evaluate_reconstruction(
            model, tokenizer, loader, device, "span", length, int(settings["seed"]) + 100 + length, int(settings["maximum_examples_per_test"])
        )
    for rate in settings["random_mask_rates"]:
        report["reconstruction"][f"random_{rate:.2f}"] = evaluate_reconstruction(
            model, tokenizer, loader, device, "random", rate, int(settings["seed"]) + int(rate * 100), int(settings["maximum_examples_per_test"])
        )
    report["continuation"] = evaluate_continuation(
        model, tokenizer, dataset, device, settings["suffix_lengths"], int(settings["seed"]), int(settings["maximum_examples_per_test"])
    )
    report["generation"] = evaluate_generation(model, tokenizer, config)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
