from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset


SOURCE_TO_ID = {"culturax": 0, "news": 1, "nctb": 2}
ID_TO_SOURCE = {value: key for key, value in SOURCE_TO_ID.items()}


@dataclass
class PackedExample:
    input_ids: np.ndarray
    attention_mask: np.ndarray
    segment_ids: np.ndarray
    nonpad_tokens: int
    document_ids: list[str]
    truncated: bool


def split_document_tokens(
    token_ids: list[int],
    paragraph_ends: list[int],
    capacity: int,
) -> list[tuple[list[int], bool]]:
    if len(token_ids) <= capacity:
        return [(token_ids, False)]
    result: list[tuple[list[int], bool]] = []
    start = 0
    boundaries = sorted(set(end for end in paragraph_ends if 0 < end <= len(token_ids)))
    while start < len(token_ids):
        hard_end = min(len(token_ids), start + capacity)
        candidates = [boundary for boundary in boundaries if start < boundary <= hard_end]
        end = max(candidates) if candidates else hard_end
        if end <= start:
            end = hard_end
        result.append((token_ids[start:end], end < len(token_ids)))
        start = end
    return result


def finalize_sequence(
    content: list[int],
    segment_ids: list[int],
    document_ids: list[str],
    *,
    cls_id: int,
    pad_id: int,
    sequence_length: int,
    truncated: bool,
) -> PackedExample:
    ids = [cls_id, *content]
    segments = [0, *segment_ids]
    if len(ids) > sequence_length:
        raise RuntimeError("Packing overflowed sequence_length")
    attention = [1] * len(ids)
    padding = sequence_length - len(ids)
    ids.extend([pad_id] * padding)
    segments.extend([0] * padding)
    attention.extend([0] * padding)
    return PackedExample(
        input_ids=np.asarray(ids, dtype=np.int32),
        attention_mask=np.asarray(attention, dtype=np.uint8),
        segment_ids=np.asarray(segments, dtype=np.int16),
        nonpad_tokens=int(sequence_length - padding),
        document_ids=document_ids.copy(),
        truncated=truncated,
    )


def iter_packed_examples(
    documents: Iterator[dict[str, Any]],
    *,
    tokenizer,
    sequence_length: int,
    max_documents: int,
) -> Iterator[PackedExample]:
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    if cls_id is None or sep_id is None or pad_id is None:
        raise ValueError("Tokenizer must define CLS, SEP and PAD")
    capacity = sequence_length - 1
    content: list[int] = []
    segments: list[int] = []
    doc_ids: list[str] = []
    segment_number = 0
    any_truncated = False

    for document in documents:
        token_ids = [int(value) for value in document["token_ids"]]
        paragraph_ends = [int(value) for value in document.get("paragraph_ends", [])]
        chunks = split_document_tokens(token_ids, paragraph_ends, capacity - 1)
        for chunk, truncated in chunks:
            needed = len(chunk) + 1
            if content and (len(content) + needed > capacity or len(doc_ids) >= max_documents):
                yield finalize_sequence(
                    content,
                    segments,
                    doc_ids,
                    cls_id=cls_id,
                    pad_id=pad_id,
                    sequence_length=sequence_length,
                    truncated=any_truncated,
                )
                content, segments, doc_ids = [], [], []
                segment_number = 0
                any_truncated = False
            if needed > capacity:
                raise RuntimeError("A document chunk is larger than packing capacity")
            segment_number += 1
            content.extend(chunk)
            content.append(sep_id)
            segments.extend([segment_number] * (len(chunk) + 1))
            doc_ids.append(str(document["document_id"]))
            any_truncated |= truncated

    if content:
        yield finalize_sequence(
            content,
            segments,
            doc_ids,
            cls_id=cls_id,
            pad_id=pad_id,
            sequence_length=sequence_length,
            truncated=any_truncated,
        )


def write_packed_shard(path: Path, examples: list[PackedExample], source: str) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "input_ids": np.stack([item.input_ids for item in examples]),
        "attention_mask": np.stack([item.attention_mask for item in examples]),
        "segment_ids": np.stack([item.segment_ids for item in examples]),
        "nonpad_tokens": np.asarray([item.nonpad_tokens for item in examples], dtype=np.int16),
        "document_count": np.asarray([len(item.document_ids) for item in examples], dtype=np.int16),
        "truncated": np.asarray([item.truncated for item in examples], dtype=np.uint8),
        "source_id": np.full(len(examples), SOURCE_TO_ID[source], dtype=np.int8),
    }
    np.savez(path, **arrays)
    metadata_path = path.with_suffix(".meta.jsonl")
    with metadata_path.open("w", encoding="utf-8") as handle:
        for item in examples:
            handle.write(json.dumps({"document_ids": item.document_ids}, ensure_ascii=False) + "\n")
    nonpad = arrays["nonpad_tokens"]
    return {
        "path": str(path),
        "metadata_path": str(metadata_path),
        "source": source,
        "rows": len(examples),
        "nonpad_tokens": int(nonpad.sum()),
        "mean_nonpad_tokens": float(nonpad.mean()) if len(nonpad) else 0.0,
        "packing_efficiency": float(nonpad.sum() / (len(examples) * arrays["input_ids"].shape[1]))
        if examples
        else 0.0,
        "documents": int(arrays["document_count"].sum()),
        "multi_document_sequences": int((arrays["document_count"] > 1).sum()),
        "truncated_sequences": int(arrays["truncated"].sum()),
    }


class PackedShardDataset(Dataset):
    def __init__(self, index_path: str | Path, cache_size: int = 2) -> None:
        self.index_path = Path(index_path)
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.shards = payload["shards"]
        self.cache_size = cache_size
        self._cache: OrderedDict[int, Any] = OrderedDict()
        shard_ids: list[int] = []
        row_ids: list[int] = []
        source_ids: list[int] = []
        nonpad: list[int] = []
        for shard_id, shard in enumerate(self.shards):
            data = np.load(shard["path"], mmap_mode="r")
            rows = int(data["input_ids"].shape[0])
            shard_ids.extend([shard_id] * rows)
            row_ids.extend(range(rows))
            source_ids.extend([SOURCE_TO_ID[shard["source"]]] * rows)
            nonpad.extend(data["nonpad_tokens"].astype(np.int32).tolist())
        self.shard_ids = np.asarray(shard_ids, dtype=np.int32)
        self.row_ids = np.asarray(row_ids, dtype=np.int32)
        self.source_ids = np.asarray(source_ids, dtype=np.int8)
        self.nonpad_tokens = np.asarray(nonpad, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.row_ids)

    def _shard(self, shard_id: int):
        if shard_id in self._cache:
            value = self._cache.pop(shard_id)
            self._cache[shard_id] = value
            return value
        value = np.load(self.shards[shard_id]["path"], mmap_mode="r")
        self._cache[shard_id] = value
        while len(self._cache) > self.cache_size:
            _, old = self._cache.popitem(last=False)
            old.close()
        return value

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        shard_id = int(self.shard_ids[index])
        row_id = int(self.row_ids[index])
        shard = self._shard(shard_id)
        return {
            "input_ids": torch.from_numpy(np.array(shard["input_ids"][row_id], dtype=np.int64, copy=True)),
            "attention_mask": torch.from_numpy(np.array(shard["attention_mask"][row_id], dtype=np.int64, copy=True)),
            "segment_ids": torch.from_numpy(np.array(shard["segment_ids"][row_id], dtype=np.int64, copy=True)),
            "source_id": torch.tensor(int(shard["source_id"][row_id]), dtype=torch.long),
            "nonpad_tokens": torch.tensor(int(shard["nonpad_tokens"][row_id]), dtype=torch.long),
        }
