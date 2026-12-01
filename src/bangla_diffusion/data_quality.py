from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Any


_BANGLA = re.compile(r"[\u0980-\u09ff]")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[।!?])\s+")
_PUNCT_RUN = re.compile(r"([^\w\s])\1{5,}", re.UNICODE)
_BOILERPLATE = re.compile(
    r"(?:আরও\s+(?:পড়ুন|পড়ুন)|সম্পর্কিত সংবাদ|শেয়ার করুন|শেয়ার করুন|"
    r"সর্বস্বত্ব সংরক্ষিত|কপিরাইট|তথ্যসূত্র|বহিঃসংযোগ)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QualityMetrics:
    raw_character_count: int
    normalized_character_count: int
    sentence_count: int
    bangla_character_ratio: float
    repeated_line_ratio: float
    repeated_sentence_ratio: float
    url_line_ratio: float
    symbol_ratio: float
    unknown_token_ratio: float
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _duplicate_ratio(items: list[str]) -> float:
    normalized = [item.strip() for item in items if item.strip()]
    if not normalized:
        return 0.0
    counts = Counter(normalized)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(normalized)


def bangla_alpha_ratio(text: str) -> float:
    alphabetic = [character for character in text if character.isalpha()]
    if not alphabetic:
        return 0.0
    return sum(bool(_BANGLA.fullmatch(character)) for character in alphabetic) / len(
        alphabetic
    )


def symbol_ratio(text: str) -> float:
    visible = [character for character in text if not character.isspace()]
    if not visible:
        return 1.0
    symbols = sum(
        not character.isalnum()
        and not bool(_BANGLA.fullmatch(character))
        and character not in "।,.!?;:'\"()[]{}%+-=*/—–…৳₹"
        for character in visible
    )
    return symbols / len(visible)


def compute_quality_metrics(raw_text: str, normalized_text: str, tokenizer) -> QualityMetrics:
    lines = [line.strip() for line in normalized_text.splitlines() if line.strip()]
    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_SPLIT.split(normalized_text)
        if sentence.strip()
    ]
    token_ids = tokenizer(
        normalized_text,
        add_special_tokens=False,
        return_attention_mask=False,
        truncation=False,
    )["input_ids"]
    unk_id = tokenizer.unk_token_id
    unknowns = sum(token_id == unk_id for token_id in token_ids) if unk_id is not None else 0
    url_lines = sum(bool(_URL.search(line)) for line in lines)
    return QualityMetrics(
        raw_character_count=len(raw_text),
        normalized_character_count=len(normalized_text),
        sentence_count=len(sentences),
        bangla_character_ratio=bangla_alpha_ratio(normalized_text),
        repeated_line_ratio=_duplicate_ratio(lines),
        repeated_sentence_ratio=_duplicate_ratio(sentences),
        url_line_ratio=(url_lines / len(lines)) if lines else 0.0,
        symbol_ratio=symbol_ratio(normalized_text),
        unknown_token_ratio=(unknowns / len(token_ids)) if token_ids else 1.0,
        token_count=len(token_ids),
    )


def quality_flags(
    text: str,
    metrics: QualityMetrics,
    source: str,
    quality_config: dict[str, Any],
) -> list[str]:
    general = quality_config["general"]
    specific = quality_config.get(source, {})

    def threshold(name: str):
        return specific.get(name, general.get(name))

    flags: list[str] = []
    if not text.strip():
        flags.append("empty_text")
    if "\ufffd" in text:
        flags.append("replacement_character")
    if metrics.token_count < int(threshold("minimum_tokens")):
        flags.append("too_short")
    if metrics.token_count > int(threshold("maximum_tokens")):
        flags.append("too_long")
    if metrics.bangla_character_ratio < float(threshold("minimum_bangla_alpha_ratio")):
        flags.append("low_bangla_ratio")
    if metrics.repeated_line_ratio > float(threshold("maximum_repeated_line_ratio")):
        flags.append("excessive_repetition")
    if metrics.repeated_sentence_ratio > float(
        threshold("maximum_repeated_sentence_ratio")
    ):
        flags.append("excessive_sentence_repetition")
    if metrics.url_line_ratio > float(threshold("maximum_url_line_ratio")):
        flags.append("url_heavy")
    if metrics.symbol_ratio > float(threshold("maximum_symbol_ratio")):
        flags.append("symbol_heavy")
    if metrics.unknown_token_ratio > float(threshold("maximum_unknown_token_ratio")):
        flags.append("ocr_corruption")
    if _PUNCT_RUN.search(text):
        flags.append("punctuation_repetition")
    if len(_BOILERPLATE.findall(text)) >= 3:
        flags.append("boilerplate")

    preferred_sentences = specific.get("preferred_minimum_sentences")
    if preferred_sentences and metrics.sentence_count < int(preferred_sentences):
        flags.append("few_sentences")
    return flags


HARD_REJECTION_FLAGS = {
    "empty_text",
    "replacement_character",
    "too_short",
    "too_long",
    "low_bangla_ratio",
    "excessive_repetition",
    "excessive_sentence_repetition",
    "url_heavy",
    "symbol_heavy",
    "boilerplate",
    "ocr_corruption",
    "punctuation_repetition",
}


def accepted(flags: list[str]) -> bool:
    return not bool(HARD_REJECTION_FLAGS.intersection(flags))


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return float(ordered[position])
