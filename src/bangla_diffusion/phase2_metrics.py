from __future__ import annotations

from collections import Counter
from typing import Iterable


def distinct_ngram(token_ids: list[int], n: int) -> float:
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return len(set(grams)) / len(grams)


def repeated_ngram_ratio(token_ids: list[int], n: int) -> float:
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    counts = Counter(grams)
    return sum(value - 1 for value in counts.values() if value > 1) / len(grams)


def maximum_repeated_phrase_count(token_ids: list[int], minimum_n: int = 2, maximum_n: int = 8) -> int:
    best = 1
    for n in range(minimum_n, min(maximum_n, len(token_ids)) + 1):
        grams = Counter(tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1))
        if grams:
            best = max(best, max(grams.values()))
    return best


def consecutive_loop(token_ids: list[int], max_phrase: int = 12, minimum_repeats: int = 3) -> bool:
    length = len(token_ids)
    for phrase_length in range(1, min(max_phrase, length // minimum_repeats) + 1):
        for start in range(0, length - phrase_length * minimum_repeats + 1):
            phrase = token_ids[start : start + phrase_length]
            repeats = 1
            cursor = start + phrase_length
            while cursor + phrase_length <= length and token_ids[cursor : cursor + phrase_length] == phrase:
                repeats += 1
                cursor += phrase_length
            if repeats >= minimum_repeats:
                return True
    return False


def repetition_metrics(token_ids: list[int]) -> dict[str, float | int | bool]:
    return {
        "distinct_1": distinct_ngram(token_ids, 1),
        "distinct_2": distinct_ngram(token_ids, 2),
        "distinct_3": distinct_ngram(token_ids, 3),
        "repeated_3gram_ratio": repeated_ngram_ratio(token_ids, 3),
        "repeated_4gram_ratio": repeated_ngram_ratio(token_ids, 4),
        "maximum_repeated_phrase_count": maximum_repeated_phrase_count(token_ids),
        "consecutive_loop": consecutive_loop(token_ids),
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
