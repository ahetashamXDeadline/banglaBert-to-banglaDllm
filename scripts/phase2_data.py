from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from bangla_diffusion.data_cleaning import normalize_and_clean
from bangla_diffusion.data_manifest import (
    DocumentRecord,
    file_sha256,
    normalized_hash,
    read_jsonl,
    stable_document_id,
    write_jsonl,
)
from bangla_diffusion.data_quality import accepted, compute_quality_metrics, quality_flags
from bangla_diffusion.dataset_sources import inspect_source_schemas, iter_source
from bangla_diffusion.deduplication import (
    NearDuplicateIndex,
    count_repeated_paragraphs,
    iter_evaluation_texts,
    remove_repeated_paragraphs,
)
from bangla_diffusion.packing_phase2 import iter_packed_examples, write_packed_shard
from bangla_diffusion.phase2_config import SOURCE_NAMES, load_phase2_config, save_resolved_config


def _tokenizer(config):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.model_initialization_path(), use_fast=True)


def _ensure_layout(config) -> None:
    for key, value in config.section("paths").items():
        if key == "stop_file":
            continue
        path = config.resolve_path(value)
        if key == "run_dir":
            path.mkdir(parents=True, exist_ok=True)
        elif path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, config.resolve_path(config.section("paths")["reports"]) / "phase2_resolved_config.json")


def command_inspect(config, args) -> None:
    report = inspect_source_schemas(config, sample_rows=args.sample_rows)
    destination = config.resolve_path(config.section("paths")["reports"]) / "dataset_schema_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved schema report: {destination}")


def _raw_snapshot_path(config, source: str) -> Path:
    return config.resolve_path(config.section("paths")["raw"]) / source / "selected_raw.jsonl"


def command_snapshot(config, args) -> None:
    tokenizer = _tokenizer(config)
    datasets = config.section("datasets")
    sources = [args.source] if args.source else list(SOURCE_NAMES)
    for source in sources:
        settings = datasets[source]
        if not settings.get("enabled", True):
            continue
        destination = _raw_snapshot_path(config, source)
        if destination.exists() and not args.overwrite:
            raise FileExistsError(f"Raw snapshot already exists: {destination}. Use --overwrite explicitly.")
        target = settings.get("target_unique_tokens")
        target_raw = None if target is None else int(target * float(settings.get("snapshot_overcollect_factor", 1.25)))
        count = 0
        token_count = 0
        rows = []
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for document in iter_source(config, source):
                row = document.to_dict()
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
                token_count += len(
                    tokenizer(
                        document.text,
                        add_special_tokens=False,
                        return_attention_mask=False,
                        truncation=False,
                    )["input_ids"]
                )
                if count % 1000 == 0:
                    print(f"{source}: snapshotted {count:,} documents / {token_count:,} raw tokens")
                if target_raw is not None and token_count >= target_raw:
                    break
        if count == 0:
            raise RuntimeError(f"Source {source} produced zero rows")
        temporary.replace(destination)
        report = {
            "source": source,
            "documents": count,
            "raw_token_estimate": token_count,
            "target_raw_tokens": target_raw,
            "snapshot_path": str(destination),
            "snapshot_sha256": file_sha256(destination),
            "dataset_settings": {
                key: value
                for key, value in settings.items()
                if key not in {"token", "hf_token"}
            },
        }
        report_path = config.resolve_path(config.section("paths")["reports"]) / f"snapshot_{source}.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved immutable snapshot: {destination}")


def _filtered_path(config, source: str) -> Path:
    return config.resolve_path(config.section("paths")["filtered"]) / f"{source}.jsonl"


def _news_balance_values(raw: dict[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    publisher = raw.get("publisher")
    category = raw.get("category")
    date = str(raw.get("date") or "")
    if publisher:
        values["publisher"] = str(publisher).strip().casefold()
    if category:
        values["category"] = str(category).strip().casefold()
    translation = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    normalized_date = date.translate(translation)
    import re
    match = re.search(r"(?:19|20)\d{2}", normalized_date)
    if match:
        values["year"] = match.group(0)
    return {key: value for key, value in values.items() if value}


def command_clean(config, args) -> None:
    tokenizer = _tokenizer(config)
    quality_config = config.section("quality")
    normalization = config.section("normalization")
    reports_root = config.resolve_path(config.section("paths")["reports"])
    reports_root.mkdir(parents=True, exist_ok=True)
    sources = [args.source] if args.source else list(SOURCE_NAMES)
    for source in sources:
        source_path = _raw_snapshot_path(config, source)
        if not source_path.exists():
            raise FileNotFoundError(f"Missing raw snapshot: {source_path}")
        accepted_path = _filtered_path(config, source)
        rejected_path = config.resolve_path(config.section("paths")["manifests"]) / f"{source}_rejected.jsonl"
        if accepted_path.exists() and not args.overwrite:
            raise FileExistsError(f"Filtered file exists: {accepted_path}")
        counts = Counter()
        accepted_tokens = 0
        balance_counts: dict[str, Counter[str]] = defaultdict(Counter)
        balance_seen: dict[str, set[str]] = defaultdict(set)
        news_settings = config.section("datasets").get("news", {})
        balance_fields = set(news_settings.get("balance_fields", []))
        max_balance_share = float(news_settings.get("max_share_per_balance_value", 1.0))
        accepted_path.parent.mkdir(parents=True, exist_ok=True)
        rejected_path.parent.mkdir(parents=True, exist_ok=True)
        accepted_tmp = accepted_path.with_suffix(".jsonl.tmp")
        rejected_tmp = rejected_path.with_suffix(".jsonl.tmp")
        with accepted_tmp.open("w", encoding="utf-8") as accepted_handle, rejected_tmp.open("w", encoding="utf-8") as rejected_handle:
            for index, raw in enumerate(read_jsonl(source_path), 1):
                raw_text = str(raw.get("text") or "")
                normalized = normalize_and_clean(
                    raw_text,
                    source,
                    normalizer_name=normalization["name"],
                    headline=raw.get("headline"),
                )
                metrics = compute_quality_metrics(raw_text, normalized, tokenizer)
                flags = quality_flags(normalized, metrics, source, quality_config)
                document_id = stable_document_id(source, raw.get("original_id"), normalized)
                record = DocumentRecord(
                    document_id=document_id,
                    source=source,
                    source_subset=raw.get("source_subset"),
                    original_id=raw.get("original_id"),
                    original_url=raw.get("original_url"),
                    publisher=raw.get("publisher"),
                    category=raw.get("category"),
                    date=raw.get("date"),
                    raw_character_count=metrics.raw_character_count,
                    normalized_character_count=metrics.normalized_character_count,
                    sentence_count=metrics.sentence_count,
                    bangla_character_ratio=metrics.bangla_character_ratio,
                    repeated_line_ratio=metrics.repeated_line_ratio,
                    url_line_ratio=metrics.url_line_ratio,
                    unknown_token_ratio=metrics.unknown_token_ratio,
                    token_count=metrics.token_count,
                    quality_flags=flags,
                    normalization_version=normalization["version"],
                    document_hash=normalized_hash(normalized),
                    split=None,
                    text=normalized,
                    metadata=raw.get("metadata") or {},
                ).to_dict()
                counts["before"] += 1
                balance_reject = False
                balance_values = _news_balance_values(raw) if source == "news" else {}
                for field, value in balance_values.items():
                    if field in balance_fields:
                        balance_seen[field].add(value)
                        if (
                            counts["accepted"] >= 1000
                            and len(balance_seen[field]) >= 5
                            and (balance_counts[field][value] + 1) / (counts["accepted"] + 1) > max_balance_share
                        ):
                            balance_reject = True
                            flags.append(f"imbalanced_{field}")
                            break
                if accepted(flags) and not balance_reject:
                    accepted_handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts["accepted"] += 1
                    accepted_tokens += metrics.token_count
                    for field, value in balance_values.items():
                        if field in balance_fields:
                            balance_counts[field][value] += 1
                else:
                    rejected_handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts.update(flags)
                if index % 1000 == 0:
                    print(f"{source}: cleaned {index:,}; accepted {counts['accepted']:,}")
        accepted_tmp.replace(accepted_path)
        rejected_tmp.replace(rejected_path)
        if counts["accepted"] == 0:
            raise RuntimeError(f"Filtering rejected every {source} document")
        report = {
            "source": source,
            "counts": dict(counts),
            "accepted_tokens": accepted_tokens,
            "balance_counts": {field: dict(values) for field, values in balance_counts.items()},
        }
        (reports_root / f"cleaning_{source}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Filtered {source}: {counts['accepted']:,} documents, {accepted_tokens:,} tokens")


def _evaluation_index(config, normalizer_name: str, dedup_config: dict[str, Any]):
    exact: set[str] = set()
    near = NearDuplicateIndex(
        threshold=float(dedup_config["jaccard_threshold"]),
        num_perm=int(dedup_config["num_perm"]),
        ngram=int(dedup_config["word_ngram"]),
    )
    root = config.resolve_path(config.section("paths")["evaluation_exclusions"])
    from bangla_diffusion.data_cleaning import basic_repair, paragraph_preserving_normalize
    from bangla_diffusion.normalization import get_normalizer

    normalizer = get_normalizer(normalizer_name)
    count = 0
    for text in iter_evaluation_texts(root):
        normalized = paragraph_preserving_normalize(basic_repair(text), normalizer)
        if not normalized:
            continue
        digest = normalized_hash(normalized)
        exact.add(digest)
        near.insert(f"eval-{count}", normalized)
        count += 1
    # Also exclude the configured fixed prompts.
    for prompt in config.section("evaluation").get("generation_prompts", []):
        normalized = paragraph_preserving_normalize(basic_repair(prompt), normalizer)
        exact.add(normalized_hash(normalized))
        near.insert(f"eval-prompt-{count}", normalized)
        count += 1
    return exact, near, count


def command_dedup(config, args) -> None:
    settings = config.section("deduplication")
    tokenizer = _tokenizer(config)
    input_paths = [_filtered_path(config, source) for source in SOURCE_NAMES]
    for path in input_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing filtered source: {path}")
    repeated = count_repeated_paragraphs(
        input_paths,
        minimum_characters=int(settings["paragraph_min_characters"]),
        frequency_threshold=int(settings["paragraph_frequency_threshold"]),
    ) if settings.get("exact_paragraph") else set()
    exact_eval, near_eval, eval_count = _evaluation_index(
        config, config.section("normalization")["name"], settings
    )
    near = NearDuplicateIndex(
        threshold=float(settings["jaccard_threshold"]),
        num_perm=int(settings["num_perm"]),
        ngram=int(settings["word_ngram"]),
    )
    seen_exact: dict[str, str] = {}
    reports = Counter()
    source_reports: dict[str, Counter] = defaultdict(Counter)
    outputs = {
        source: config.resolve_path(config.section("paths")["deduplicated"]) / f"{source}.jsonl"
        for source in SOURCE_NAMES
    }
    handles = {}
    for source, path in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Deduplicated file exists: {path}")
        handles[source] = path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8")
    try:
        for source in settings["source_priority"]:
            for row in read_jsonl(_filtered_path(config, source)):
                source_reports[source]["before"] += 1
                text = remove_repeated_paragraphs(
                    str(row["text"]), repeated, int(settings["paragraph_min_characters"])
                )
                if not text.strip():
                    source_reports[source]["paragraph_only"] += 1
                    continue
                row["token_count"] = len(
                    tokenizer(text, add_special_tokens=False, return_attention_mask=False, truncation=False)["input_ids"]
                )
                if row["token_count"] < int(config.section("quality")[source].get("minimum_tokens", 1)):
                    source_reports[source]["too_short_after_paragraph_dedup"] += 1
                    continue
                digest = normalized_hash(text)
                if digest in exact_eval:
                    row["quality_flags"].append("evaluation_overlap")
                    source_reports[source]["evaluation_overlap"] += 1
                    continue
                if near_eval.query(text):
                    row["quality_flags"].append("evaluation_overlap")
                    source_reports[source]["evaluation_overlap_near"] += 1
                    continue
                if digest in seen_exact:
                    row["quality_flags"].append("duplicate_exact")
                    source_reports[source]["duplicate_exact"] += 1
                    reports["cross_or_within_exact"] += 1
                    continue
                matches = near.query(text) if settings.get("near_duplicate") else []
                if matches:
                    row["quality_flags"].append("duplicate_near")
                    row["metadata"]["duplicate_of"] = matches[0]
                    source_reports[source]["duplicate_near"] += 1
                    continue
                if settings.get("near_duplicate"):
                    near.insert(row["document_id"], text)
                seen_exact[digest] = row["document_id"]
                row["text"] = text
                row["normalized_character_count"] = len(text)
                row["document_hash"] = digest
                handles[source].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                source_reports[source]["survived"] += 1
                source_reports[source]["surviving_tokens"] += int(row["token_count"])
    finally:
        for handle in handles.values():
            handle.close()
    for source, path in outputs.items():
        path.with_suffix(".jsonl.tmp").replace(path)
        if source_reports[source]["survived"] == 0:
            raise RuntimeError(f"Deduplication left source {source} empty")
    quota_status = {}
    for source in SOURCE_NAMES:
        target = config.section("datasets")[source].get("target_unique_tokens")
        actual = int(source_reports[source]["surviving_tokens"])
        quota_status[source] = {"target_unique_tokens": target, "actual_unique_tokens": actual}
        if target is not None and actual < int(target):
            raise RuntimeError(
                f"{source} reached only {actual:,} deduplicated tokens; target is {int(target):,}. "
                "Increase snapshot_overcollect_factor and rebuild this source."
            )
    report = {
        "evaluation_documents_indexed": eval_count,
        "repeated_paragraph_hashes": len(repeated),
        "quota_status": quota_status,
        "sources": {source: dict(values) for source, values in source_reports.items()},
    }
    report_path = config.resolve_path(config.section("paths")["reports"]) / "deduplication_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _split_key(row: dict[str, Any], fields: list[str]) -> str:
    metadata = row.get("metadata") or {}
    for field in fields:
        value = row.get(field) or metadata.get(field)
        if value is not None and str(value).strip():
            return f"{field}:{value}"
    return f"document_id:{row['document_id']}"


def command_split(config, args) -> None:
    settings = config.section("split")
    fraction = float(settings["validation_fraction"])
    seed = int(settings["seed"])
    root = config.resolve_path(config.section("paths")["splits"])
    root.mkdir(parents=True, exist_ok=True)
    report = {}
    for source in SOURCE_NAMES:
        input_path = config.resolve_path(config.section("paths")["deduplicated"]) / f"{source}.jsonl"
        train_path = root / f"{source}_train.jsonl"
        val_path = root / f"{source}_validation.jsonl"
        if (train_path.exists() or val_path.exists()) and not args.overwrite:
            raise FileExistsError(f"Split outputs already exist for {source}")
        counts = Counter()
        with train_path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as train_handle, val_path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as val_handle:
            for row in read_jsonl(input_path):
                key = _split_key(row, settings["group_fields"])
                digest = hashlib.sha256(f"{seed}\0{source}\0{key}".encode()).digest()
                score = int.from_bytes(digest[:8], "big") / 2**64
                split = "validation" if score < fraction else "train"
                row["split"] = split
                target = val_handle if split == "validation" else train_handle
                target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts[split] += 1
                counts[f"{split}_tokens"] += int(row["token_count"])
        train_path.with_suffix(".jsonl.tmp").replace(train_path)
        val_path.with_suffix(".jsonl.tmp").replace(val_path)
        if counts["train"] == 0 or counts["validation"] == 0:
            raise RuntimeError(f"Document split is empty for {source}: {dict(counts)}")
        report[source] = dict(counts)
    destination = config.resolve_path(config.section("paths")["reports"]) / "split_report.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _write_tokenized_shards(config, tokenizer, source: str, split: str, overwrite: bool) -> list[dict[str, Any]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("Tokenized Parquet shards require pyarrow") from error
    input_path = config.resolve_path(config.section("paths")["splits"]) / f"{source}_{split}.jsonl"
    output_dir = config.resolve_path(config.section("paths")["tokenized"]) / source / split
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if list(output_dir.glob("*.parquet")) and not overwrite:
        raise FileExistsError(f"Tokenized shards already exist: {output_dir}")
    shard_size = int(config.section("packing")["tokenized_documents_per_shard"])
    rows: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []

    def flush(shard_number: int) -> None:
        if not rows:
            return
        path = output_dir / f"part-{shard_number:05d}.parquet"
        table = pa.Table.from_pylist(rows, schema=pa.schema([
            ("document_id", pa.string()),
            ("source", pa.string()),
            ("token_ids", pa.list_(pa.int32())),
            ("paragraph_ends", pa.list_(pa.int32())),
            ("token_count", pa.int32()),
        ]))
        pq.write_table(table, path, compression="zstd")
        manifests.append({"path": str(path), "rows": len(rows), "tokens": sum(item["token_count"] for item in rows)})
        rows.clear()

    shard = 0
    for row in read_jsonl(input_path):
        token_ids: list[int] = []
        paragraph_ends: list[int] = []
        paragraphs = [item.strip() for item in str(row["text"]).split("\n\n") if item.strip()]
        for paragraph in paragraphs:
            paragraph_ids = tokenizer(
                paragraph, add_special_tokens=False, return_attention_mask=False, truncation=False
            )["input_ids"]
            token_ids.extend(int(value) for value in paragraph_ids)
            paragraph_ends.append(len(token_ids))
        if not token_ids:
            continue
        rows.append({
            "document_id": row["document_id"],
            "source": source,
            "token_ids": token_ids,
            "paragraph_ends": paragraph_ends,
            "token_count": len(token_ids),
        })
        if len(rows) >= shard_size:
            flush(shard)
            shard += 1
    flush(shard)
    if not manifests:
        raise RuntimeError(f"Tokenization produced no shards for {source}/{split}")
    (output_dir / "index.json").write_text(json.dumps({"shards": manifests}, indent=2) + "\n", encoding="utf-8")
    return manifests


def command_tokenize(config, args) -> None:
    tokenizer = _tokenizer(config)
    report = {}
    for source in SOURCE_NAMES:
        report[source] = {}
        for split in ("train", "validation"):
            report[source][split] = _write_tokenized_shards(config, tokenizer, source, split, args.overwrite)
    destination = config.resolve_path(config.section("paths")["reports"]) / "tokenization_report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved tokenization report: {destination}")


def _iter_tokenized_documents(index_path: Path) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    for shard in payload["shards"]:
        table = pq.read_table(shard["path"])
        columns = table.to_pydict()
        for index in range(table.num_rows):
            yield {key: columns[key][index] for key in columns}


def _pack_source_split(config, tokenizer, source: str, split: str, overwrite: bool) -> list[dict[str, Any]]:
    input_index = config.resolve_path(config.section("paths")["tokenized"]) / source / split / "index.json"
    output_dir = config.resolve_path(config.section("paths")["packed"]) / source / split
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if list(output_dir.glob("*.npz")) and not overwrite:
        raise FileExistsError(f"Packed shards already exist: {output_dir}")
    settings = config.section("packing")
    shard_size = int(settings["packed_sequences_per_shard"])
    examples = []
    manifests = []
    shard_number = 0
    for example in iter_packed_examples(
        _iter_tokenized_documents(input_index),
        tokenizer=tokenizer,
        sequence_length=config.sequence_length,
        max_documents=int(settings["max_documents_per_sequence"]),
    ):
        examples.append(example)
        if len(examples) >= shard_size:
            manifests.append(write_packed_shard(output_dir / f"part-{shard_number:05d}.npz", examples, source))
            examples = []
            shard_number += 1
    if examples:
        manifests.append(write_packed_shard(output_dir / f"part-{shard_number:05d}.npz", examples, source))
    if not manifests:
        raise RuntimeError(f"Packing produced no sequences for {source}/{split}")
    (output_dir / "index.json").write_text(json.dumps({"shards": manifests}, indent=2) + "\n", encoding="utf-8")
    return manifests


def command_pack(config, args) -> None:
    tokenizer = _tokenizer(config)
    all_indexes = {}
    for split in ("train", "validation"):
        combined = []
        for source in SOURCE_NAMES:
            combined.extend(_pack_source_split(config, tokenizer, source, split, args.overwrite))
        index_path = config.resolve_path(config.section("paths")["packed"]) / f"{split}_index.json"
        index_path.write_text(json.dumps({"sequence_length": config.sequence_length, "shards": combined}, indent=2) + "\n", encoding="utf-8")
        all_indexes[split] = {"path": str(index_path), "shards": combined}
    destination = config.resolve_path(config.section("paths")["reports"]) / "packing_report.json"
    destination.write_text(json.dumps(all_indexes, indent=2) + "\n", encoding="utf-8")
    print(f"Packed indexes: {all_indexes['train']['path']} and {all_indexes['validation']['path']}")


def command_all(config, args) -> None:
    command_inspect(config, argparse.Namespace(sample_rows=2000))
    shared = argparse.Namespace(source=None, overwrite=args.overwrite)
    command_snapshot(config, shared)
    command_clean(config, shared)
    command_dedup(config, shared)
    command_split(config, shared)
    command_tokenize(config, shared)
    command_pack(config, shared)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare the BanglaBERT Phase-2 corpus")
    parser.add_argument("--config", default="configs/phase2_10k.json")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("--sample-rows", type=int, default=2000)
    for name in ("snapshot", "clean"):
        item = subparsers.add_parser(name)
        item.add_argument("--source", choices=list(SOURCE_NAMES))
        item.add_argument("--overwrite", action="store_true")
    for name in ("dedup", "split", "tokenize", "pack", "all"):
        item = subparsers.add_parser(name)
        item.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_phase2_config(args.config)
    _ensure_layout(config)
    commands = {
        "inspect": command_inspect,
        "snapshot": command_snapshot,
        "clean": command_clean,
        "dedup": command_dedup,
        "split": command_split,
        "tokenize": command_tokenize,
        "pack": command_pack,
        "all": command_all,
    }
    commands[args.command](config, args)


if __name__ == "__main__":
    main()
