from __future__ import annotations

import argparse
import math

import torch

from .normalization import get_normalizer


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
        selected = torch.multinomial(
            probabilities, num_samples=1, generator=generator
        ).squeeze(-1)
        tokens = indices.gather(-1, selected[:, None]).squeeze(-1)
        # Rank positions using probability under the full distribution. The
        # renormalized top-k probability is only a sampling distribution.
        confidence = scaled.log_softmax(dim=-1).gather(
            -1, tokens[:, None]
        ).squeeze(-1)
        return tokens, confidence
    probabilities = scaled.softmax(dim=-1)
    tokens = torch.multinomial(
        probabilities, num_samples=1, generator=generator
    ).squeeze(-1)
    confidence = probabilities.gather(-1, tokens[:, None]).squeeze(-1)
    return tokens, confidence


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    *,
    prompt: str = "",
    length: int = 64,
    steps: int = 64,
    temperature: float = 0.0,
    top_k: int = 50,
    seed: int = 42,
) -> str:
    if length < 1 or steps < 1:
        raise ValueError("length and steps must be positive")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if tokenizer.mask_token_id is None:
        raise ValueError("Tokenizer has no mask token")

    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)

    prompt_ids = tokenizer(
        prompt, add_special_tokens=False, return_attention_mask=False
    )["input_ids"]
    cls_id, sep_id, mask_id = (
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.mask_token_id,
    )
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer must have CLS and SEP tokens")
    ids = [cls_id] + prompt_ids
    generation_start = len(ids)
    ids.extend([mask_id] * length)
    ids.append(sep_id)

    max_positions = getattr(model.config, "max_position_embeddings", len(ids))
    if len(ids) > max_positions:
        raise ValueError(
            f"Prompt + generation requires {len(ids)} positions, but the model "
            f"supports {max_positions}. Shorten --prompt or --length."
        )

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    generation_slice = slice(generation_start, generation_start + length)
    forbidden = set(tokenizer.all_special_ids)

    model.eval()
    for step in range(steps):
        current = input_ids[0, generation_slice]
        masked_locations = current.eq(mask_id).nonzero(as_tuple=False).flatten()
        if masked_locations.numel() == 0:
            break
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        candidate_logits = logits[0, generation_slice][masked_locations].float()
        if forbidden:
            candidate_logits[:, list(forbidden)] = -torch.inf
        tokens, confidence = _sample_candidates(
            candidate_logits, temperature, top_k, generator
        )

        progress = (step + 1) / steps
        target_remaining = math.ceil(length * (1.0 - progress))
        reveal_count = max(
            1, int(masked_locations.numel()) - max(0, target_remaining)
        )
        reveal_count = min(reveal_count, int(masked_locations.numel()))
        chosen = confidence.topk(reveal_count).indices
        absolute = generation_start + masked_locations[chosen]
        input_ids[0, absolute] = tokens[chosen]

    # A short schedule can leave masks because of rounding; finish greedily.
    current = input_ids[0, generation_slice]
    if current.eq(mask_id).any():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        final_logits = logits[0, generation_slice].float()
        if forbidden:
            final_logits[:, list(forbidden)] = -torch.inf
        fill = current.eq(mask_id)
        current[fill] = final_logits[fill].argmax(dim=-1)

    generated = input_ids[0, generation_slice].tolist()
    return tokenizer.decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a Bangla masked-diffusion LM")
    parser.add_argument("--model", required=True, help="Final model/checkpoint path")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="auto uses CUDA when available and otherwise CPU",
    )
    parser.add_argument(
        "--normalizer", choices=["banglabert", "unicode", "none"], default="banglabert"
    )
    args = parser.parse_args()

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = (
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(
        args.model, dtype=dtype
    ).to(device)
    prompt = get_normalizer(args.normalizer)(args.prompt)
    print(
        generate(
            model,
            tokenizer,
            prompt=prompt,
            length=args.length,
            steps=args.steps,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
