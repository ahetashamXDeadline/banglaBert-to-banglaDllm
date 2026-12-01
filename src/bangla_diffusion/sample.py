from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

import torch

from .normalization import get_normalizer


@dataclass
class GenerationResult:
    generated_token_ids: list[int]
    raw_generation_token_ids: list[int]
    text: str
    terminated: bool
    eos_index: int | None


def _sample_candidates(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature <= 0:
        probabilities = logits.softmax(dim=-1)
        confidence, tokens = probabilities.max(dim=-1)
        return tokens, confidence
    scaled = logits.float() / temperature
    if top_k > 0 and top_k < scaled.size(-1):
        values, indices = torch.topk(scaled, top_k, dim=-1)
        probabilities = values.softmax(dim=-1)
        selected = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
        tokens = indices.gather(-1, selected[:, None]).squeeze(-1)
        confidence = scaled.log_softmax(dim=-1).gather(
            -1, tokens[:, None]
        ).squeeze(-1)
        return tokens, confidence
    probabilities = scaled.softmax(dim=-1)
    tokens = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
    confidence = probabilities.gather(-1, tokens[:, None]).squeeze(-1)
    return tokens, confidence


def _trim(ids: list[int], sep_id: int) -> tuple[list[int], bool, int | None]:
    try:
        index = ids.index(sep_id)
    except ValueError:
        return ids, False, None
    return ids[:index], True, index


@torch.inference_mode()
def generate_details_from_prefix_ids(
    model,
    tokenizer,
    prefix_ids: list[int],
    *,
    length: int = 64,
    steps: int = 64,
    temperature: float = 0.0,
    top_k: int = 50,
    seed: int = 42,
) -> GenerationResult:
    if length < 1 or steps < 1:
        raise ValueError("length and steps must be positive")
    if temperature < 0 or top_k < 0:
        raise ValueError("temperature and top_k must be non-negative")
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    if None in (cls_id, sep_id, mask_id, pad_id):
        raise ValueError("Tokenizer must define CLS, SEP, MASK and PAD")

    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    ids = [cls_id, *prefix_ids, *([mask_id] * length), sep_id]
    generation_start = 1 + len(prefix_ids)
    generation_stop = generation_start + length
    max_positions = getattr(model.config, "max_position_embeddings", len(ids))
    if len(ids) > max_positions:
        raise ValueError(
            f"Prompt + generation requires {len(ids)} positions, but the model supports "
            f"{max_positions}."
        )
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    forbidden = {cls_id, pad_id, mask_id}
    model.eval()

    for step in range(steps):
        current = input_ids[0, generation_start:generation_stop]
        existing_sep = current.eq(sep_id).nonzero(as_tuple=False).flatten()
        active_end = int(existing_sep.min().item()) if len(existing_sep) else length
        masked_locations = current[:active_end].eq(mask_id).nonzero(as_tuple=False).flatten()
        if masked_locations.numel() == 0:
            break
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        candidate_logits = logits[0, generation_start:generation_stop][masked_locations].float()
        candidate_logits[:, list(forbidden)] = -torch.inf
        tokens, confidence = _sample_candidates(
            candidate_logits, temperature, top_k, generator
        )
        progress = (step + 1) / steps
        target_remaining = math.ceil(max(1, active_end) * (1.0 - progress))
        reveal_count = max(1, int(masked_locations.numel()) - max(0, target_remaining))
        reveal_count = min(reveal_count, int(masked_locations.numel()))
        chosen = confidence.topk(reveal_count).indices
        chosen_locations = masked_locations[chosen]
        chosen_tokens = tokens[chosen]

        sep_choices = chosen_locations[chosen_tokens.eq(sep_id)]
        earliest_new_sep = int(sep_choices.min().item()) if len(sep_choices) else None
        for location, token in zip(chosen_locations.tolist(), chosen_tokens.tolist()):
            if earliest_new_sep is not None and location > earliest_new_sep:
                continue
            input_ids[0, generation_start + location] = token
        if earliest_new_sep is not None:
            after = generation_start + earliest_new_sep + 1
            input_ids[0, after:] = pad_id
            attention_mask[0, after:] = 0

    current = input_ids[0, generation_start:generation_stop]
    existing_sep = current.eq(sep_id).nonzero(as_tuple=False).flatten()
    active_end = int(existing_sep.min().item()) if len(existing_sep) else length
    remaining = current[:active_end].eq(mask_id)
    if remaining.any():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        final_logits = logits[0, generation_start:generation_stop].float()
        final_logits[:, list(forbidden)] = -torch.inf
        fill_positions = remaining.nonzero(as_tuple=False).flatten()
        for location in fill_positions.tolist():
            token = int(final_logits[location].argmax().item())
            input_ids[0, generation_start + location] = token
            if token == sep_id:
                input_ids[0, generation_start + location + 1 :] = pad_id
                attention_mask[0, generation_start + location + 1 :] = 0
                break

    raw = input_ids[0, generation_start:generation_stop].tolist()
    raw_without_padding = [token for token in raw if token != pad_id]
    trimmed, terminated, eos_index = _trim(raw_without_padding, sep_id)
    text = tokenizer.decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True
    ).strip()
    return GenerationResult(trimmed, raw_without_padding, text, terminated, eos_index)


@torch.inference_mode()
def generate_details(
    model,
    tokenizer,
    *,
    prompt: str = "",
    length: int = 64,
    steps: int = 64,
    temperature: float = 0.0,
    top_k: int = 50,
    seed: int = 42,
) -> GenerationResult:
    prefix_ids = tokenizer(
        prompt, add_special_tokens=False, return_attention_mask=False
    )["input_ids"]
    return generate_details_from_prefix_ids(
        model,
        tokenizer,
        list(prefix_ids),
        length=length,
        steps=steps,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
    )


@torch.inference_mode()
def generate(model, tokenizer, **kwargs) -> str:
    """Backward-compatible text-only API used by existing tests and scripts."""
    return generate_details(model, tokenizer, **kwargs).text


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a Bangla masked-diffusion LM")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--normalizer", choices=["banglabert", "unicode", "none"], default="banglabert")
    parser.add_argument("--json", action="store_true", help="Print IDs and EOS status as JSON")
    args = parser.parse_args()

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(args.model, dtype=dtype).to(device)
    prompt = get_normalizer(args.normalizer)(args.prompt)
    result = generate_details(
        model,
        tokenizer,
        prompt=prompt,
        length=args.length,
        steps=args.steps,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(result.text)
        print(f"[terminated={result.terminated}, eos_index={result.eos_index}]")


if __name__ == "__main__":
    main()
