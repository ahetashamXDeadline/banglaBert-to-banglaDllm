from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class DocumentRecord:
    document_id: str
    source: str
    source_subset: str | None
    original_id: str | None
    original_url: str | None
    publisher: str | None
    category: str | None
    date: str | None
    raw_character_count: int
    normalized_character_count: int
    sentence_count: int
    bangla_character_ratio: float
    repeated_line_ratio: float
    url_line_ratio: float
    unknown_token_ratio: float
    token_count: int
    quality_flags: list[str]
    normalization_version: str
    document_hash: str
    split: str | None
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DocumentRecord":
        known = {item.name for item in cls.__dataclass_fields__.values()}
        return cls(**{key: value.get(key) for key in known})


def stable_document_id(source: str, original_id: str | None, text: str) -> str:
    identity = f"{source}\0{original_id or ''}\0{text[:4096]}"
    return f"{source}-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:24]}"


def normalized_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    temporary.replace(destination)
    return count


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Corrupt JSONL at {source}:{line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {source}:{line_number}")
            yield value


def file_sha256(path: str | Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def manifest_hashes(paths: Iterable[str | Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in paths:
        path = Path(item)
        if path.exists() and path.is_file():
            result[str(path)] = file_sha256(path)
    return result
