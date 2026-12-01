from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict

import torch

from bangla_diffusion.normalization import get_normalizer
from bangla_diffusion.sample import generate_details
from bangla_diffusion.sample_blockwise import compute_repetition_statistics, generate_blockwise


def distinct(ids: list[int], n: int) -> float:
    grams = [tuple(ids[i : i + n]) for i in range(max(0, len(ids) - n + 1))]
    return len(set(grams)) / len(grams) if grams else 0.0


def metrics(ids: list[int]) -> dict[str, object]:
    repetition = compute_repetition_statistics(ids)
    return {
        "distinct_1": distinct(ids, 1),
        "distinct_2": distinct(ids, 2),
        "distinct_3": distinct(ids, 3),
        **asdict(repetition),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and fixed-block V1 at matched NFE")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--length", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--steps-per-block", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--normalizer", choices=["banglabert", "unicode", "none"], default="banglabert")
    args = parser.parse_args()
    if args.length < 1 or args.block_size < 1 or args.steps_per_block < 1:
        parser.error("length, block-size and steps-per-block must be positive")

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    prompt = get_normalizer(args.normalizer)(args.prompt)
    blocks = math.ceil(args.length / args.block_size)
    blockwise_nfe_budget = blocks * args.steps_per_block

    baseline_nfe = 0

    def count_baseline_forward(_module, _inputs, _output):
        nonlocal baseline_nfe
        baseline_nfe += 1

    hook = model.register_forward_hook(count_baseline_forward)
    started = time.perf_counter()
    try:
        baseline = generate_details(
            model, tokenizer, prompt=prompt, length=args.length, steps=blockwise_nfe_budget,
            temperature=args.temperature, top_k=args.top_k, seed=args.seed,
        )
    finally:
        hook.remove()
    baseline_latency = time.perf_counter() - started
    blockwise = generate_blockwise(
        model, tokenizer, prompt=prompt, block_size=args.block_size, blocks=blocks,
        steps_per_block=args.steps_per_block, max_tokens=args.length,
        temperature=args.temperature, top_k=args.top_k, seed=args.seed,
    )
    report = {
        "configuration": {
            "prompt": prompt, "length": args.length, "temperature": args.temperature,
            "baseline_steps": blockwise_nfe_budget, "block_size": args.block_size,
            "blocks": blocks, "steps_per_block": args.steps_per_block,
        },
        "baseline": {
            "text": baseline.text, "nfe": baseline_nfe,
            "latency_seconds": baseline_latency,
            "generated_token_count": len(baseline.generated_token_ids),
            "terminated": baseline.terminated, "eos_index": baseline.eos_index,
            **metrics(baseline.generated_token_ids),
        },
        "blockwise": {
            "text": blockwise.text, "nfe": blockwise.nfe,
            "latency_seconds": blockwise.latency_seconds,
            "generated_token_count": blockwise.generated_token_count,
            "terminated": blockwise.terminated,
            "termination_reason": blockwise.termination_reason,
            "eos_index": blockwise.eos_index,
            **asdict(blockwise.repetition),
            "distinct_1": distinct(blockwise.generated_token_ids, 1),
            "distinct_2": distinct(blockwise.generated_token_ids, 2),
            "distinct_3": distinct(blockwise.generated_token_ids, 3),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
