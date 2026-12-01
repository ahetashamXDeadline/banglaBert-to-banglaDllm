from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import torch

from bangla_diffusion.normalization import get_normalizer
from bangla_diffusion.sample_blockwise import generate_blockwise
from bangla_diffusion.sample_blockwise_v2 import QualityConfig, generate_quality_first


def distinct(ids: list[int], n: int) -> float:
    grams = [tuple(ids[i : i + n]) for i in range(max(0, len(ids) - n + 1))]
    return len(set(grams)) / len(grams) if grams else 0.0


def summary(result, *, quality_first: bool) -> dict[str, object]:
    ids = result.generated_token_ids
    data: dict[str, object] = {
        "text": result.text,
        "generated_token_count": len(ids),
        "distinct_1": distinct(ids, 1),
        "distinct_2": distinct(ids, 2),
        "distinct_3": distinct(ids, 3),
        "terminated": result.terminated,
        "termination_reason": result.termination_reason,
        "eos_index": result.eos_index,
        "latency_seconds": result.latency_seconds,
    }
    if quality_first:
        data.update({
            "base_nfe": result.base_nfe,
            "refinement_nfe": result.refinement_nfe,
            "total_nfe": result.total_nfe,
            "refinement_count": result.refinement_count,
            "remasked_token_count": result.remasked_token_count,
            "blocks_accepted": [item.accepted for item in result.diagnostics],
        })
    else:
        data["total_nfe"] = result.nfe
        data["repetition"] = asdict(result.repetition)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fixed V1 with quality-first V2")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--length", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--steps-per-block", type=int, default=10)
    parser.add_argument("--max-refinements", type=int, default=6)
    parser.add_argument("--refinement-steps", type=int, default=5)
    parser.add_argument("--refinement-patience", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--normalizer", choices=["banglabert", "unicode", "none"], default="banglabert")
    args = parser.parse_args()
    if args.length < 1 or args.block_size < 1:
        parser.error("length and block-size must be positive")

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device).eval()
    prompt = get_normalizer(args.normalizer)(args.prompt)
    blocks = (args.length + args.block_size - 1) // args.block_size
    common = dict(
        prompt=prompt, block_size=args.block_size, blocks=blocks,
        steps_per_block=args.steps_per_block, max_tokens=args.length,
        temperature=args.temperature, top_k=args.top_k, seed=args.seed,
    )
    v1 = generate_blockwise(model, tokenizer, **common)
    config = QualityConfig(
        max_refinements=args.max_refinements,
        refinement_steps=args.refinement_steps,
        refinement_patience=args.refinement_patience,
    )
    v2 = generate_quality_first(model, tokenizer, quality=config, **common)
    print(json.dumps({
        "configuration": vars(args),
        "v1_fixed": summary(v1, quality_first=False),
        "v2_quality_first": summary(v2, quality_first=True),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
