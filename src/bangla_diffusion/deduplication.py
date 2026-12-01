from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Any

from .data_manifest import read_jsonl


_WORD = re.compile(r"[\w\u0980-\u09ff]+", re.UNICODE)


def paragraph_hash(paragraph: str) -> str:
    stable = " ".join(paragraph.split())
    return hashlib.sha256(stable.encode("utf-8")).hexdigest()


def count_repeated_paragraphs(
    paths: Iterable[str | Path],
    *,
    minimum_characters: int,
    frequency_threshold: int,
) -> set[str]:
    counts: Counter[str] = Counter()
    for path in paths:
        for row in read_jsonl(path):
            for paragraph in str(row.get("text", "")).split("\n\n"):
                if len(paragraph) >= minimum_characters:
                    counts[paragraph_hash(paragraph)] += 1
    return {digest for digest, count in counts.items() if count >= frequency_threshold}


def remove_repeated_paragraphs(text: str, repeated_hashes: set[str], min_chars: int) -> str:
    kept = []
    for paragraph in text.split("\n\n"):
        if len(paragraph) >= min_chars and paragraph_hash(paragraph) in repeated_hashes:
            continue
        if paragraph.strip():
            kept.append(paragraph.strip())
    return "\n\n".join(kept)


def shingles(text: str, n: int = 5) -> set[str]:
    words = [item.casefold() for item in _WORD.findall(text)]
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[index : index + n]) for index in range(len(words) - n + 1)}


def minhash_for_text(text: str, *, ngram: int, num_perm: int):
    try:
        from datasketch import MinHash
    except ImportError as error:
        raise RuntimeError(
            "Near deduplication requires datasketch. Run: pip install -r requirements-phase2.txt"
        ) from error
    value = MinHash(num_perm=num_perm)
    for shingle in shingles(text, ngram):
        value.update(shingle.encode("utf-8"))
    return value


class NearDuplicateIndex:
    def __init__(self, *, threshold: float, num_perm: int, ngram: int) -> None:
        try:
            from datasketch import MinHashLSH
        except ImportError as error:
            raise RuntimeError("datasketch is required for near deduplication") from error
        self.threshold = threshold
        self.num_perm = num_perm
        self.ngram = ngram
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._counter = 0

    def query(self, text: str) -> list[str]:
        signature = minhash_for_text(text, ngram=self.ngram, num_perm=self.num_perm)
        return list(self.lsh.query(signature))

    def insert(self, key: str, text: str) -> None:
        signature = minhash_for_text(text, ngram=self.ngram, num_perm=self.num_perm)
        self.lsh.insert(key, signature)
        self._counter += 1

    def query_and_insert(self, key: str, text: str) -> list[str]:
        signature = minhash_for_text(text, ngram=self.ngram, num_perm=self.num_perm)
        matches = list(self.lsh.query(signature))
        if not matches:
            self.lsh.insert(key, signature)
            self._counter += 1
        return matches


def iter_evaluation_texts(directory: str | Path) -> Iterator[str]:
    root = Path(directory)
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix in {".txt", ".md"}:
                text = path.read_text(encoding="utf-8")
                for block in re.split(r"\n\s*\n", text):
                    if block.strip():
                        yield block.strip()
            elif suffix in {".jsonl"}:
                for row in read_jsonl(path):
                    for field in ("text", "prompt", "context", "passage", "answer"):
                        value = row.get(field)
                        if isinstance(value, str) and value.strip():
                            yield value.strip()
            elif suffix == ".json":
                import json

                value = json.loads(path.read_text(encoding="utf-8"))
                stack: list[Any] = [value]
                while stack:
                    item = stack.pop()
                    if isinstance(item, dict):
                        stack.extend(item.values())
                    elif isinstance(item, list):
                        stack.extend(item)
                    elif isinstance(item, str) and item.strip():
                        yield item.strip()
            elif suffix == ".csv":
                import csv

                with path.open("r", encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        for field in ("text", "prompt", "context", "passage", "answer"):
                            value = row.get(field)
                            if value and value.strip():
                                yield value.strip()
        except (UnicodeDecodeError, OSError):
            continue
