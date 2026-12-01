from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from .normalization import get_normalizer
from .sample import _sample_candidates
from .sample_blockwise import _validate_special_tokens, compute_repetition_statistics


@dataclass(frozen=True)
class QualityConfig:
    min_mean_confidence: float = 0.70
    min_token_confidence: float = 0.45
    max_low_confidence_fraction: float = 0.20
    max_mean_entropy: float = 5.0
    min_mean_margin: float = 0.20
    max_flip_rate: float = 0.35
    rep3_threshold: float = 0.35
    rep4_threshold: float = 0.25
    block_overlap_threshold: float = 0.70
    max_refinements: int = 6
    refinement_steps: int = 5
    refinement_patience: int = 2
    max_remask_fraction: float = 0.60
    aggressive_remask_fraction: float = 0.90


@dataclass
class TokenQuality:
    position: int
    token_id: int
    confidence: float
    entropy: float
    margin: float
    flip_count: int
    stable_steps: int
    repetition_risk: bool
    uncertainty_risk: bool
    instability_risk: bool


@dataclass
class BlockQuality:
    mean_confidence: float
    low_percentile_confidence: float
    low_confidence_fraction: float
    mean_entropy: float
    mean_margin: float
    flip_rate: float
    unstable_token_fraction: float
    repeated_3gram_ratio: float
    repeated_4gram_ratio: float
    previous_block_overlap: float
    exact_repeated_block: bool
    accepted: bool
    rejection_reasons: list[str]
    quality_score: float
    token_quality: list[TokenQuality]


@dataclass
class RefinementAttempt:
    attempt: int
    text: str
    token_ids: list[int]
    remasked_positions: list[int]
    nfe: int
    metrics: BlockQuality


@dataclass
class BlockDiagnostic:
    block_id: int
    initial: RefinementAttempt
    refinements: list[RefinementAttempt]
    selected_attempt: int
    accepted: bool
    final_text: str
    final_token_ids: list[int]


@dataclass
class QualityFirstResult:
    prompt: str
    prompt_token_ids: list[int]
    blocks: list[list[int]]
    block_texts: list[str]
    generated_token_ids: list[int]
    raw_generation_token_ids: list[int]
    text: str
    generated_token_count: int
    base_nfe: int
    refinement_nfe: int
    total_nfe: int
    refinement_count: int
    remasked_token_count: int
    terminated: bool
    termination_reason: str
    eos_index: int | None
    latency_seconds: float
    diagnostics: list[BlockDiagnostic]


@dataclass
class PredictionHistory:
    top1: list[list[int]]
    confidence: list[list[float]]
    entropy: list[list[float]]
    margin: list[list[float]]

    @classmethod
    def empty(cls, size: int) -> "PredictionHistory":
        return cls(*([[ ] for _ in range(size)] for _ in range(4)))

    def extend(self, other: "PredictionHistory") -> None:
        for target_group, source_group in zip(
            (self.top1, self.confidence, self.entropy, self.margin),
            (other.top1, other.confidence, other.entropy, other.margin),
        ):
            for target, source in zip(target_group, source_group):
                target.extend(source)


def _validate_config(config: QualityConfig) -> None:
    probabilities = (
        config.min_mean_confidence, config.min_token_confidence,
        config.max_low_confidence_fraction, config.min_mean_margin,
        config.max_flip_rate, config.rep3_threshold, config.rep4_threshold,
        config.block_overlap_threshold, config.max_remask_fraction,
        config.aggressive_remask_fraction,
    )
    if any(value < 0 or value > 1 for value in probabilities):
        raise ValueError("confidence, margin, ratio, overlap and remask thresholds must be in [0, 1]")
    if config.max_mean_entropy < 0:
        raise ValueError("max_mean_entropy must be non-negative")
    if config.max_refinements < 0 or config.refinement_steps < 1 or config.refinement_patience < 1:
        raise ValueError("refinement limits must be non-negative and steps/patience positive")


def _record_predictions(logits: torch.Tensor, history: PredictionHistory) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = logits.float().softmax(dim=-1)
    top2_probabilities, top2_tokens = probabilities.topk(2, dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    margin = top2_probabilities[:, 0] - top2_probabilities[:, 1]
    for position in range(logits.size(0)):
        history.top1[position].append(int(top2_tokens[position, 0].item()))
        history.confidence[position].append(float(top2_probabilities[position, 0].item()))
        history.entropy[position].append(float(entropy[position].item()))
        history.margin[position].append(float(margin[position].item()))
    return top2_tokens[:, 0], top2_probabilities[:, 0]


@torch.inference_mode()
def _solve_masked_positions(
    model: Any,
    tokenizer: Any,
    committed_ids: list[int],
    candidate: list[int],
    masked_positions: list[int],
    *,
    steps: int,
    temperature: float,
    top_k: int,
    generator: torch.Generator,
) -> tuple[list[int], PredictionHistory, int]:
    cls_id, sep_id, mask_id, pad_id = _validate_special_tokens(tokenizer)
    if not masked_positions:
        return list(candidate), PredictionHistory.empty(len(candidate)), 0
    if any(position < 0 or position >= len(candidate) for position in masked_positions):
        raise ValueError("masked position lies outside the current block")
    device = next(model.parameters()).device
    block_start = len(committed_ids)
    working = list(candidate)
    for position in masked_positions:
        working[position] = mask_id
    input_ids = torch.tensor([[*committed_ids, *working, sep_id]], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    forbidden = {cls_id, pad_id, mask_id}
    history = PredictionHistory.empty(len(candidate))
    nfe = 0

    for step in range(steps):
        current = input_ids[0, block_start : block_start + len(candidate)]
        masked = current.eq(mask_id).nonzero(as_tuple=False).flatten()
        if masked.numel() == 0:
            break
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        nfe += 1
        block_logits = logits[0, block_start : block_start + len(candidate)].float()
        block_logits[:, list(forbidden)] = -torch.inf
        _record_predictions(block_logits, history)
        sampled, confidence = _sample_candidates(block_logits[masked], temperature, top_k, generator)
        target_remaining = math.ceil(len(masked_positions) * (1.0 - (step + 1) / steps))
        reveal_count = max(1, int(masked.numel()) - max(0, target_remaining))
        reveal_count = min(reveal_count, int(masked.numel()))
        chosen = confidence.topk(reveal_count).indices
        for location, token in zip(masked[chosen].tolist(), sampled[chosen].tolist()):
            input_ids[0, block_start + location] = token

    result = input_ids[0, block_start : block_start + len(candidate)].tolist()
    if mask_id in result:
        raise RuntimeError("Refinement ended with unresolved MASK tokens")
    return result, history, nfe


def _ngram_repetition_positions(context: list[int], block: list[int]) -> tuple[set[int], float, float]:
    combined = [*context, *block]
    block_start = len(context)
    risky: set[int] = set()
    ratios: dict[int, float] = {}
    for n in (3, 4):
        grams = [tuple(combined[i : i + n]) for i in range(max(0, len(combined) - n + 1))]
        positions_by_gram: dict[tuple[int, ...], list[int]] = {}
        for start, gram in enumerate(grams):
            positions_by_gram.setdefault(gram, []).append(start)
        repeated_occurrences = 0
        for starts in positions_by_gram.values():
            if len(starts) < 2:
                continue
            repeated_occurrences += len(starts) - 1
            for start in starts:
                for absolute in range(start, start + n):
                    if block_start <= absolute < block_start + len(block):
                        risky.add(absolute - block_start)
        ratios[n] = repeated_occurrences / len(grams) if grams else 0.0
    return risky, ratios[3], ratios[4]


def _previous_overlap(context: list[int], block: list[int]) -> tuple[float, bool]:
    if not context or not block:
        return 0.0, False
    if len(context) >= len(block):
        windows = [context[start : start + len(block)] for start in range(len(context) - len(block) + 1)]
        similarities = [sum(a == b for a, b in zip(window, block)) / len(block) for window in windows]
        return max(similarities, default=0.0), block in windows
    similarity = sum(a == b for a, b in zip(context[-len(block) :], block[-len(context) :])) / len(block)
    return similarity, False


def _flip_count(tokens: list[int]) -> int:
    return sum(left != right for left, right in zip(tokens, tokens[1:]))


def _stable_steps(tokens: list[int]) -> int:
    if not tokens:
        return 0
    final = tokens[-1]
    count = 0
    for token in reversed(tokens):
        if token != final:
            break
        count += 1
    return count


def evaluate_block_quality(
    context: list[int], block: list[int], history: PredictionHistory, config: QualityConfig
) -> BlockQuality:
    repetition_positions, rep3, rep4 = _ngram_repetition_positions(context, block)
    overlap, exact_repeat = _previous_overlap(context, block)
    token_metrics: list[TokenQuality] = []
    for position, token in enumerate(block):
        confidence = history.confidence[position][-1] if history.confidence[position] else 0.0
        entropy = history.entropy[position][-1] if history.entropy[position] else float("inf")
        margin = history.margin[position][-1] if history.margin[position] else 0.0
        flips = _flip_count(history.top1[position])
        comparisons = max(1, len(history.top1[position]) - 1)
        token_metrics.append(TokenQuality(
            position=position, token_id=token, confidence=confidence, entropy=entropy,
            margin=margin, flip_count=flips, stable_steps=_stable_steps(history.top1[position]),
            repetition_risk=position in repetition_positions,
            uncertainty_risk=(confidence < config.min_token_confidence or entropy > config.max_mean_entropy or margin < config.min_mean_margin),
            instability_risk=(flips / comparisons > config.max_flip_rate),
        ))
    confidences = [token.confidence for token in token_metrics]
    entropies = [token.entropy for token in token_metrics]
    margins = [token.margin for token in token_metrics]
    flip_rates = [token.flip_count / max(1, len(history.top1[token.position]) - 1) for token in token_metrics]
    sorted_confidence = sorted(confidences)
    low_index = max(0, math.ceil(0.10 * len(sorted_confidence)) - 1)
    mean_confidence = sum(confidences) / len(confidences)
    low_fraction = sum(value < config.min_token_confidence for value in confidences) / len(confidences)
    mean_entropy = sum(entropies) / len(entropies)
    mean_margin = sum(margins) / len(margins)
    flip_rate = sum(flip_rates) / len(flip_rates)
    unstable_fraction = sum(token.instability_risk for token in token_metrics) / len(token_metrics)
    reasons: list[str] = []
    if mean_confidence < config.min_mean_confidence: reasons.append("mean confidence below threshold")
    if low_fraction > config.max_low_confidence_fraction: reasons.append("too many low-confidence tokens")
    if mean_entropy > config.max_mean_entropy: reasons.append("mean entropy above threshold")
    if mean_margin < config.min_mean_margin: reasons.append("mean top1-top2 margin below threshold")
    if flip_rate > config.max_flip_rate: reasons.append("prediction flip rate above threshold")
    if rep3 > config.rep3_threshold: reasons.append("repeated 3-gram ratio above threshold")
    if rep4 > config.rep4_threshold: reasons.append("repeated 4-gram ratio above threshold")
    if overlap > config.block_overlap_threshold: reasons.append("previous-block overlap above threshold")
    if exact_repeat: reasons.append("exact repeated block")
    # Repetition penalties dominate confidence bonuses by design.
    score = (
        mean_confidence + mean_margin - 0.10 * min(mean_entropy, 20.0) - flip_rate
        - 2.0 * rep3 - 2.5 * rep4 - 2.0 * overlap - (2.0 if exact_repeat else 0.0)
        - 0.5 * low_fraction
    )
    return BlockQuality(
        mean_confidence, sorted_confidence[low_index], low_fraction, mean_entropy,
        mean_margin, flip_rate, unstable_fraction, rep3, rep4, overlap, exact_repeat,
        not reasons, reasons, score, token_metrics,
    )


def select_risky_positions(metrics: BlockQuality, config: QualityConfig) -> list[int]:
    risks: list[tuple[float, int]] = []
    for token in metrics.token_quality:
        risk = 0.0
        if token.repetition_risk: risk += 3.0
        if token.uncertainty_risk: risk += 1.0 + max(0.0, config.min_token_confidence - token.confidence)
        if token.instability_risk: risk += 1.0 + token.flip_count
        if risk > 0: risks.append((risk, token.position))
    if not risks:
        return []
    block_size = len(metrics.token_quality)
    aggressive = metrics.exact_repeated_block or len(risks) / block_size >= config.aggressive_remask_fraction
    limit_fraction = 1.0 if aggressive else config.max_remask_fraction
    limit = max(1, math.ceil(block_size * limit_fraction))
    return [position for _, position in sorted(risks, reverse=True)[:limit]]


def _attempt(
    number: int, tokenizer: Any, tokens: list[int], remasked: list[int], nfe: int,
    metrics: BlockQuality,
) -> RefinementAttempt:
    text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
    return RefinementAttempt(number, text, list(tokens), list(remasked), nfe, metrics)


@torch.inference_mode()
def generate_quality_first_from_prefix_ids(
    model: Any, tokenizer: Any, prefix_ids: list[int], *, prompt: str = "",
    block_size: int = 10, blocks: int = 5, steps_per_block: int = 10,
    max_tokens: int | None = None, temperature: float = 0.0, top_k: int = 50,
    seed: int = 42, quality: QualityConfig | None = None,
) -> QualityFirstResult:
    quality = quality or QualityConfig()
    _validate_config(quality)
    if block_size < 1 or blocks < 1 or steps_per_block < 1:
        raise ValueError("block_size, blocks and steps_per_block must be positive")
    if temperature < 0 or top_k < 0:
        raise ValueError("temperature and top_k must be non-negative")
    cls_id, sep_id, _, _ = _validate_special_tokens(tokenizer)
    requested_limit = block_size * blocks if max_tokens is None else max_tokens
    max_positions = int(getattr(model.config, "max_position_embeddings", 512))
    token_limit = min(requested_limit, max_positions - len(prefix_ids) - 2)
    if token_limit < 1:
        raise ValueError("Prompt leaves no model positions available for generation")
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    committed = [cls_id, *prefix_ids]
    repetition_context: list[int] = list(prefix_ids)
    generated: list[int] = []
    final_blocks: list[list[int]] = []
    diagnostics: list[BlockDiagnostic] = []
    base_nfe = refinement_nfe = refinement_count = remasked_count = 0
    terminated = False
    eos_index: int | None = None
    started = time.perf_counter()
    model.eval()

    for block_id in range(1, blocks + 1):
        size = min(block_size, token_limit - len(generated))
        if size <= 0: break
        initial_seed = [tokenizer.mask_token_id] * size
        candidate, cumulative_history, used_nfe = _solve_masked_positions(
            model, tokenizer, committed, initial_seed, list(range(size)),
            steps=steps_per_block, temperature=temperature, top_k=top_k, generator=generator,
        )
        base_nfe += used_nfe
        metrics = evaluate_block_quality(repetition_context, candidate, cumulative_history, quality)
        initial = _attempt(0, tokenizer, candidate, list(range(size)), used_nfe, metrics)
        attempts: list[RefinementAttempt] = []
        best_tokens, best_metrics, best_attempt = list(candidate), metrics, 0
        failures_to_improve = 0

        while not metrics.accepted and len(attempts) < quality.max_refinements:
            risky = select_risky_positions(metrics, quality)
            if not risky or failures_to_improve >= quality.refinement_patience:
                break
            refined, new_history, used_nfe = _solve_masked_positions(
                model, tokenizer, committed, candidate, risky,
                steps=quality.refinement_steps, temperature=temperature, top_k=top_k, generator=generator,
            )
            cumulative_history.extend(new_history)
            refinement_nfe += used_nfe
            refinement_count += 1
            remasked_count += len(risky)
            candidate = refined
            metrics = evaluate_block_quality(repetition_context, candidate, cumulative_history, quality)
            attempt_number = len(attempts) + 1
            attempts.append(_attempt(attempt_number, tokenizer, candidate, risky, used_nfe, metrics))
            if metrics.quality_score > best_metrics.quality_score:
                best_tokens, best_metrics, best_attempt = list(candidate), metrics, attempt_number
                failures_to_improve = 0
            else:
                failures_to_improve += 1
            if metrics.accepted:
                best_tokens, best_metrics, best_attempt = list(candidate), metrics, attempt_number
                break

        if sep_id in best_tokens:
            sep_at = best_tokens.index(sep_id)
            clean = best_tokens[:sep_at]
            eos_index = len(generated) + sep_at
            terminated = True
        else:
            clean = best_tokens
        final_blocks.append(clean)
        generated.extend(clean)
        committed.extend(clean)
        repetition_context.extend(clean)
        final_text = tokenizer.decode(clean, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
        diagnostics.append(BlockDiagnostic(
            block_id, initial, attempts, best_attempt, best_metrics.accepted, final_text, clean,
        ))
        if terminated: break

    if terminated: reason = "sep"
    elif len(generated) >= token_limit: reason = "max_tokens" if max_tokens is not None else "max_blocks"
    else: reason = "max_blocks"
    text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
    raw = list(generated)
    if terminated: raw.insert(eos_index if eos_index is not None else len(raw), sep_id)
    return QualityFirstResult(
        prompt, list(prefix_ids), final_blocks,
        [tokenizer.decode(block, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip() for block in final_blocks],
        generated, raw, text, len(generated), base_nfe, refinement_nfe,
        base_nfe + refinement_nfe, refinement_count, remasked_count, terminated,
        reason, eos_index, time.perf_counter() - started, diagnostics,
    )


def generate_quality_first(model: Any, tokenizer: Any, *, prompt: str = "", **kwargs: Any) -> QualityFirstResult:
    prefix = tokenizer(prompt, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    return generate_quality_first_from_prefix_ids(model, tokenizer, list(prefix), prompt=prompt, **kwargs)


def _print_attempt(label: str, attempt: RefinementAttempt) -> None:
    metrics = attempt.metrics
    print(f"{label}: {attempt.text}")
    print(f"  mean confidence: {metrics.mean_confidence:.4f}")
    print(f"  low-percentile confidence: {metrics.low_percentile_confidence:.4f}")
    print(f"  mean entropy: {metrics.mean_entropy:.4f}")
    print(f"  mean margin: {metrics.mean_margin:.4f}")
    print(f"  flip rate: {metrics.flip_rate:.4f}")
    print(f"  repeated-3gram: {metrics.repeated_3gram_ratio:.4f}")
    print(f"  repeated-4gram: {metrics.repeated_4gram_ratio:.4f}")
    print(f"  previous-block overlap: {metrics.previous_block_overlap:.4f}")
    print(f"  quality accepted: {'YES' if metrics.accepted else 'NO'}")
    for reason in metrics.rejection_reasons:
        print(f"  - {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality-first blockwise masked-diffusion sampler (V2)")
    parser.add_argument("--model", required=True); parser.add_argument("--prompt", default="")
    parser.add_argument("--block-size", type=int, default=10); parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--steps-per-block", type=int, default=10); parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float, default=0.0); parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42); parser.add_argument("--quality-first", action="store_true")
    parser.add_argument("--min-mean-confidence", type=float, default=0.70)
    parser.add_argument("--min-token-confidence", type=float, default=0.45)
    parser.add_argument("--max-low-confidence-fraction", type=float, default=0.20)
    parser.add_argument("--max-mean-entropy", type=float, default=5.0)
    parser.add_argument("--min-mean-margin", type=float, default=0.20)
    parser.add_argument("--max-flip-rate", type=float, default=0.35)
    parser.add_argument("--rep3-threshold", type=float, default=0.35)
    parser.add_argument("--rep4-threshold", type=float, default=0.25)
    parser.add_argument("--block-overlap-threshold", type=float, default=0.70)
    parser.add_argument("--max-refinements", type=int, default=6)
    parser.add_argument("--refinement-steps", type=int, default=5)
    parser.add_argument("--refinement-patience", type=int, default=2)
    parser.add_argument("--max-remask-fraction", type=float, default=0.60)
    parser.add_argument("--aggressive-remask-fraction", type=float, default=0.90)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--normalizer", choices=["banglabert", "unicode", "none"], default="banglabert")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    if args.device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)
    prompt = get_normalizer(args.normalizer)(args.prompt)
    config = QualityConfig(**{
        field.name: getattr(args, field.name) for field in QualityConfig.__dataclass_fields__.values()
    })
    result = generate_quality_first(
        model, tokenizer, prompt=prompt, block_size=args.block_size, blocks=args.blocks,
        steps_per_block=args.steps_per_block, max_tokens=args.max_tokens,
        temperature=args.temperature, top_k=args.top_k, seed=args.seed, quality=config,
    )
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2)); return
    print(f"Prompt: {result.prompt}")
    for diagnostic in result.diagnostics:
        print(f"\nBlock {diagnostic.block_id}")
        _print_attempt("initial", diagnostic.initial)
        for attempt in diagnostic.refinements: _print_attempt(f"refinement {attempt.attempt}", attempt)
        print(f"final: {diagnostic.final_text} (selected attempt {diagnostic.selected_attempt})")
    print(f"\nFinal generated text: {result.text}")
    print(f"generated token count: {result.generated_token_count}")
    print(f"base_nfe: {result.base_nfe}"); print(f"refinement_nfe: {result.refinement_nfe}")
    print(f"total_nfe: {result.total_nfe}"); print(f"refinement_count: {result.refinement_count}")
    print(f"remasked_token_count: {result.remasked_token_count}")
    print(f"terminated: {result.terminated}"); print(f"termination_reason: {result.termination_reason}")
    print(f"eos_index: {result.eos_index}")


if __name__ == "__main__":
    main()
