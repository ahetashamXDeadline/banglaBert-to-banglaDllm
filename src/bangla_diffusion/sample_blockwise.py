from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from .normalization import get_normalizer
from .sample import _sample_candidates


@dataclass
class RepetitionStats:
    repeated_2gram_ratio: float
    repeated_3gram_ratio: float
    repeated_4gram_ratio: float
    maximum_repeated_phrase_count: int
    consecutive_token_repetition: int
    loop_detected: bool


@dataclass
class BlockwiseGenerationResult:
    prompt: str
    prompt_token_ids: list[int]
    blocks: list[list[int]]
    block_texts: list[str]
    generated_token_ids: list[int]
    raw_generation_token_ids: list[int]
    text: str
    generated_token_count: int
    nfe: int
    terminated: bool
    termination_reason: str
    eos_index: int | None
    latency_seconds: float
    repetition: RepetitionStats


def append_mask_block(context_ids: list[int], mask_id: int, size: int) -> list[int]:
    """Return a new sequence; committed context is never mutated."""
    if size < 1:
        raise ValueError("block size must be positive")
    return [*context_ids, *([mask_id] * size)]


def compute_repetition_statistics(ids: list[int]) -> RepetitionStats:
    ratios: dict[int, float] = {}
    maximum = 1 if ids else 0
    for n in (2, 3, 4):
        grams = [tuple(ids[i : i + n]) for i in range(max(0, len(ids) - n + 1))]
        counts = {gram: grams.count(gram) for gram in set(grams)}
        repeated = sum(count - 1 for count in counts.values() if count > 1)
        ratios[n] = repeated / len(grams) if grams else 0.0
        maximum = max(maximum, max(counts.values(), default=0))
    consecutive = sum(left == right for left, right in zip(ids, ids[1:]))
    loop = ratios[3] >= 0.25 or ratios[4] >= 0.20 or consecutive >= 3
    return RepetitionStats(ratios[2], ratios[3], ratios[4], maximum, consecutive, loop)


def _validate_special_tokens(tokenizer: Any) -> tuple[int, int, int, int]:
    values = (
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.mask_token_id,
        tokenizer.pad_token_id,
    )
    if any(value is None for value in values):
        raise ValueError("Tokenizer must define CLS, SEP, MASK and PAD")
    return tuple(int(value) for value in values)  # type: ignore[return-value]


@torch.inference_mode()
def denoise_current_block(
    model: Any,
    tokenizer: Any,
    committed_ids: list[int],
    *,
    block_size: int,
    steps: int,
    temperature: float,
    top_k: int,
    generator: torch.Generator,
) -> tuple[list[int], int]:
    """Denoise one fresh block while all preceding token IDs remain immutable."""
    if block_size < 1 or steps < 1:
        raise ValueError("block_size and steps must be positive")
    cls_id, sep_id, mask_id, pad_id = _validate_special_tokens(tokenizer)
    device = next(model.parameters()).device
    block_start = len(committed_ids)
    # A trailing SEP is structural context, not a pre-generated EOS candidate.
    sequence = [*append_mask_block(committed_ids, mask_id, block_size), sep_id]
    max_positions = int(getattr(model.config, "max_position_embeddings", len(sequence)))
    if len(sequence) > max_positions:
        raise ValueError(f"Sequence requires {len(sequence)} positions; model supports {max_positions}")
    input_ids = torch.tensor([sequence], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    forbidden = {cls_id, pad_id, mask_id}
    nfe = 0

    for step in range(steps):
        current = input_ids[0, block_start : block_start + block_size]
        masked = current.eq(mask_id).nonzero(as_tuple=False).flatten()
        if masked.numel() == 0:
            break
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        nfe += 1
        candidates = logits[0, block_start : block_start + block_size][masked].float()
        candidates[:, list(forbidden)] = -torch.inf
        tokens, confidence = _sample_candidates(candidates, temperature, top_k, generator)
        target_remaining = math.ceil(block_size * (1.0 - (step + 1) / steps))
        reveal_count = max(1, int(masked.numel()) - max(0, target_remaining))
        reveal_count = min(reveal_count, int(masked.numel()))
        chosen = confidence.topk(reveal_count).indices
        chosen_locations = masked[chosen]
        chosen_tokens = tokens[chosen]
        sep_locations = chosen_locations[chosen_tokens.eq(sep_id)]
        earliest_sep = int(sep_locations.min().item()) if len(sep_locations) else None
        for location, token in zip(chosen_locations.tolist(), chosen_tokens.tolist()):
            if earliest_sep is None or location <= earliest_sep:
                input_ids[0, block_start + location] = token
        if earliest_sep is not None:
            return input_ids[0, block_start : block_start + earliest_sep + 1].tolist(), nfe

    block = input_ids[0, block_start : block_start + block_size].tolist()
    if mask_id in block:
        raise RuntimeError("Denoising schedule ended with unresolved MASK tokens")
    return block, nfe


@torch.inference_mode()
def generate_blockwise_from_prefix_ids(
    model: Any,
    tokenizer: Any,
    prefix_ids: list[int],
    *,
    prompt: str = "",
    block_size: int = 10,
    blocks: int = 5,
    steps_per_block: int = 10,
    max_tokens: int | None = None,
    temperature: float = 0.0,
    top_k: int = 50,
    seed: int = 42,
) -> BlockwiseGenerationResult:
    if block_size < 1 or blocks < 1 or steps_per_block < 1:
        raise ValueError("block_size, blocks and steps_per_block must be positive")
    if temperature < 0 or top_k < 0:
        raise ValueError("temperature and top_k must be non-negative")
    token_limit = block_size * blocks if max_tokens is None else max_tokens
    if token_limit < 1:
        raise ValueError("max_tokens must be positive")
    cls_id, sep_id, _, _ = _validate_special_tokens(tokenizer)
    max_positions = int(getattr(model.config, "max_position_embeddings", 512))
    available = max_positions - len(prefix_ids) - 2  # CLS and structural SEP
    token_limit = min(token_limit, available)
    if token_limit < 1:
        raise ValueError("Prompt leaves no model positions available for generation")

    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    committed = [cls_id, *prefix_ids]
    generated: list[int] = []
    output_blocks: list[list[int]] = []
    nfe = 0
    terminated = False
    eos_index: int | None = None
    start_time = time.perf_counter()
    model.eval()

    for _ in range(blocks):
        remaining = token_limit - len(generated)
        if remaining <= 0:
            break
        current_size = min(block_size, remaining)
        block, block_nfe = denoise_current_block(
            model,
            tokenizer,
            committed,
            block_size=current_size,
            steps=steps_per_block,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
        )
        nfe += block_nfe
        if sep_id in block:
            sep_at = block.index(sep_id)
            clean_block = block[:sep_at]
            eos_index = len(generated) + sep_at
            terminated = True
        else:
            clean_block = block
        output_blocks.append(clean_block)
        generated.extend(clean_block)
        committed.extend(clean_block)
        if terminated:
            break

    if terminated:
        reason = "sep"
    elif len(generated) >= token_limit:
        reason = "max_tokens" if max_tokens is not None else "max_blocks"
    else:
        reason = "max_blocks"
    text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
    block_texts = [
        tokenizer.decode(block, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
        for block in output_blocks
    ]
    raw = [*generated]
    if terminated:
        raw.insert(eos_index if eos_index is not None else len(raw), sep_id)
    return BlockwiseGenerationResult(
        prompt=prompt,
        prompt_token_ids=list(prefix_ids),
        blocks=output_blocks,
        block_texts=block_texts,
        generated_token_ids=generated,
        raw_generation_token_ids=raw,
        text=text,
        generated_token_count=len(generated),
        nfe=nfe,
        terminated=terminated,
        termination_reason=reason,
        eos_index=eos_index,
        latency_seconds=time.perf_counter() - start_time,
        repetition=compute_repetition_statistics(generated),
    )


def generate_blockwise(model: Any, tokenizer: Any, *, prompt: str = "", **kwargs: Any) -> BlockwiseGenerationResult:
    prefix_ids = tokenizer(prompt, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    return generate_blockwise_from_prefix_ids(model, tokenizer, list(prefix_ids), prompt=prompt, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed blockwise Bangla masked-diffusion sampler (V1)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--steps-per-block", type=int, default=10)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--normalizer", choices=["banglabert", "unicode", "none"], default="banglabert")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(args.model, dtype=dtype).to(device)
    prompt = get_normalizer(args.normalizer)(args.prompt)
    result = generate_blockwise(
        model, tokenizer, prompt=prompt, block_size=args.block_size, blocks=args.blocks,
        steps_per_block=args.steps_per_block, max_tokens=args.max_tokens,
        temperature=args.temperature, top_k=args.top_k, seed=args.seed,
    )
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return
    print(f"Prompt: {result.prompt}")
    for index, block in enumerate(result.block_texts, 1):
        print(f"Block {index}: {block}")
    print(f"Final generated text: {result.text}")
    print(f"generated token count: {result.generated_token_count}")
    print(f"total model forward passes / NFE: {result.nfe}")
    print(f"terminated: {result.terminated}")
    print(f"termination_reason: {result.termination_reason}")
    print(f"eos_index: {result.eos_index}")


if __name__ == "__main__":
    main()
