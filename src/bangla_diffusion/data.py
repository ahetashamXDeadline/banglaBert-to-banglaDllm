from __future__ import annotations

import json
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import IterableDataset, get_worker_info

from .config import DataConfig
from .normalization import bengali_fraction, get_normalizer


def _local_records(path: str, source: str, text_column: str) -> Iterator[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        if source == "text":
            for line in handle:
                text = line.strip()
                if text:
                    yield {text_column: text}
        else:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if text_column not in value:
                    raise KeyError(
                        f"{path}:{line_number} has no {text_column!r} field"
                    )
                yield {text_column: str(value[text_column])}


class LocalRecords:
    """Re-iterable local file source (unlike a one-shot generator)."""

    def __init__(self, path: str, source: str, text_column: str) -> None:
        self.path = path
        self.source = source
        self.text_column = text_column

    def __iter__(self) -> Iterator[dict[str, str]]:
        return _local_records(self.path, self.source, self.text_column)


class BufferedShuffle:
    """Re-iterable, bounded-memory shuffle for local record streams."""

    def __init__(self, records: Iterable[dict[str, Any]], size: int, seed: int) -> None:
        self.records = records
        self.size = size
        self.seed = seed

    def __iter__(self) -> Iterator[dict[str, Any]]:
        rng = random.Random(self.seed)
        iterator = iter(self.records)
        buffer: list[dict[str, Any]] = []
        for _ in range(self.size):
            try:
                buffer.append(next(iterator))
            except StopIteration:
                break
        for record in iterator:
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = record
        rng.shuffle(buffer)
        yield from buffer


def load_records(config: DataConfig, split: str) -> Iterable[dict[str, Any]]:
    if config.source == "hf":
        from datasets import load_dataset

        split_name = (
            config.validation_split if split == "validation" else config.train_split
        )
        if split_name is None:
            split_name = config.train_split
        dataset = load_dataset(
            config.dataset_name,
            config.dataset_config,
            split=split_name,
            streaming=config.streaming,
        )
        # When validation is carved from the training split, both iterators use
        # the same deterministic order so take(N) and skip(N) remain disjoint.
        should_shuffle = split == "train" or config.validation_split is None
        if should_shuffle and config.shuffle_buffer > 1:
            dataset = dataset.shuffle(
                seed=config.shuffle_seed, buffer_size=config.shuffle_buffer
            )
        return dataset

    file_path = (
        config.validation_file if split == "validation" else config.train_file
    )
    if file_path is None:
        file_path = config.train_file
    assert file_path is not None
    records: Iterable[dict[str, Any]] = LocalRecords(
        file_path, config.source, config.text_column
    )
    should_shuffle = split == "train" or config.validation_file is None
    if should_shuffle and config.shuffle_buffer > 1:
        records = BufferedShuffle(records, config.shuffle_buffer, config.shuffle_seed)
    return records


class PackedTokenDataset(IterableDataset):
    """Stream documents and concatenate them into fixed-length token blocks."""

    def __init__(
        self,
        records: Iterable[dict[str, Any]],
        tokenizer: Any,
        config: DataConfig,
        *,
        skip_documents: int = 0,
        take_documents: int | None = None,
    ) -> None:
        super().__init__()
        self.records = records
        self.tokenizer = tokenizer
        self.config = config
        self.skip_documents = skip_documents
        self.take_documents = take_documents
        # A normalizer closure is deliberately not stored here: closures are not
        # picklable under Windows DataLoader's multiprocessing "spawn" mode.

    def _records_for_worker(self) -> Iterable[dict[str, Any]]:
        records = self.records
        info = get_worker_info()
        if info is not None and hasattr(records, "shard"):
            records = records.shard(num_shards=info.num_workers, index=info.id)
        elif info is not None:
            records = (
                record
                for index, record in enumerate(records)
                if index % info.num_workers == info.id
            )
        return records

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        normalize = get_normalizer(self.config.normalizer)
        content_length = self.config.sequence_length - 2
        buffer: list[int] = []
        accepted = 0
        skipped = 0
        separator = self.tokenizer.sep_token_id
        classifier = self.tokenizer.cls_token_id
        if separator is None or classifier is None:
            raise ValueError("The tokenizer must define cls_token_id and sep_token_id")

        for record in self._records_for_worker():
            text = normalize(str(record.get(self.config.text_column, ""))).strip()
            if not text or bengali_fraction(text) < self.config.min_bengali_fraction:
                continue
            if skipped < self.skip_documents:
                skipped += 1
                continue
            if self.take_documents is not None and accepted >= self.take_documents:
                break
            accepted += 1
            token_ids = self.tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )["input_ids"]
            buffer.extend(token_ids)
            if self.config.add_eos_between_documents:
                buffer.append(separator)

            while len(buffer) >= content_length:
                content = buffer[:content_length]
                del buffer[:content_length]
                # BanglaBERT is BERT/ELECTRA-style: one CLS prefix and one SEP
                # suffix. Construct explicitly because Transformers 5 removed
                # build_inputs_with_special_tokens from its Rust-backed wrapper.
                ids = [classifier, *content, separator]
                if len(ids) != self.config.sequence_length:
                    raise RuntimeError(
                        "Tokenizer added an unexpected number of special tokens: "
                        f"got {len(ids)}, expected {self.config.sequence_length}"
                    )
                yield {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(ids), dtype=torch.long),
                }


def make_datasets(config: DataConfig, tokenizer: Any):
    train_records = load_records(config, "train")
    if config.validation_split or config.validation_file:
        validation_records = load_records(config, "validation")
        train_skip = 0
    else:
        validation_records = load_records(config, "train")
        train_skip = config.validation_documents

    train_dataset = PackedTokenDataset(
        train_records, tokenizer, config, skip_documents=train_skip
    )
    validation_dataset = PackedTokenDataset(
        validation_records,
        tokenizer,
        config,
        take_documents=config.validation_documents,
    )
    return train_dataset, validation_dataset
