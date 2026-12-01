from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bangla_diffusion.data_manifest import read_jsonl
from bangla_diffusion.data_quality import percentile
from bangla_diffusion.phase2_config import SOURCE_NAMES, load_phase2_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Create machine- and human-readable Phase-2 data audits")
    parser.add_argument("--config", default="configs/phase2_10k.json")
    parser.add_argument("--manual-samples", type=int, default=500)
    args = parser.parse_args()
    config = load_phase2_config(args.config)
    reports_root = config.resolve_path(config.section("paths")["reports"])
    reports_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(config.section("split")["seed"]))
    report = {
        "sequence_length": config.sequence_length,
        "effective_batch_size": config.effective_batch_size,
        "planned_token_positions": config.total_token_positions,
        "sources": {},
        "packing": {},
    }
    manual_rows = []
    for source in SOURCE_NAMES:
        filtered = config.resolve_path(config.section("paths")["filtered"]) / f"{source}.jsonl"
        deduped = config.resolve_path(config.section("paths")["deduplicated"]) / f"{source}.jsonl"
        rows = list(read_jsonl(deduped))
        token_lengths = [int(row["token_count"]) for row in rows]
        sentences = [int(row["sentence_count"]) for row in rows]
        bangla = [float(row["bangla_character_ratio"]) for row in rows]
        repetition = [float(row["repeated_line_ratio"]) for row in rows]
        unknown = [float(row.get("unknown_token_ratio", 0.0) or 0.0) for row in rows]
        cleaning_path = reports_root / f"cleaning_{source}.json"
        cleaning = json.loads(cleaning_path.read_text(encoding="utf-8")) if cleaning_path.exists() else {}
        snapshot_path = reports_root / f"snapshot_{source}.json"
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8")) if snapshot_path.exists() else {}
        split_path = reports_root / "split_report.json"
        split_report = json.loads(split_path.read_text(encoding="utf-8")) if split_path.exists() else {}
        dedup_path = reports_root / "deduplication_report.json"
        dedup_report = json.loads(dedup_path.read_text(encoding="utf-8")) if dedup_path.exists() else {}
        source_dedup = dedup_report.get("sources", {}).get(source, {})
        report["sources"][source] = {
            "documents_before_filtering": int(cleaning.get("counts", {}).get("before", 0)),
            "documents_after_filtering": int(cleaning.get("counts", {}).get("accepted", 0)),
            "tokens_before_filtering": int(snapshot.get("raw_token_estimate", 0)),
            "tokens_after_filtering": int(cleaning.get("accepted_tokens", 0)),
            "rejection_reasons": {k: v for k, v in cleaning.get("counts", {}).items() if k not in {"before", "accepted"}},
            "filtered_documents": sum(1 for _ in read_jsonl(filtered)),
            "deduplicated_documents": len(rows),
            "deduplicated_tokens": sum(token_lengths),
            "exact_duplicates_removed": int(source_dedup.get("duplicate_exact", 0)),
            "near_duplicates_removed": int(source_dedup.get("duplicate_near", 0)),
            "evaluation_overlaps_removed": int(source_dedup.get("evaluation_overlap", 0)) + int(source_dedup.get("evaluation_overlap_near", 0)),
            "median_token_length": percentile(token_lengths, 0.50),
            "p90_token_length": percentile(token_lengths, 0.90),
            "p99_token_length": percentile(token_lengths, 0.99),
            "mean_sentence_count": sum(sentences) / max(1, len(sentences)),
            "bangla_ratio_p10": percentile(bangla, 0.10),
            "bangla_ratio_median": percentile(bangla, 0.50),
            "repetition_p90": percentile(repetition, 0.90),
            "mean_unknown_token_ratio": sum(unknown) / max(1, len(unknown)),
            "deduplication": source_dedup,
            "train_validation": split_report.get(source, {}),
        }
        selected = rng.sample(rows, min(args.manual_samples, len(rows)))
        for row in selected:
            manual_rows.append({
                "document_id": row["document_id"],
                "source": source,
                "text": row["text"],
                "token_count": row["token_count"],
                "sentence_count": row["sentence_count"],
                "bangla_character_ratio": row["bangla_character_ratio"],
                "repeated_line_ratio": row["repeated_line_ratio"],
                "quality_flags": "|".join(row.get("quality_flags", [])),
                "review_label": "",
                "review_note": "",
            })
    packed_root = config.resolve_path(config.section("paths")["packed"])
    for split in ("train", "validation"):
        payload = json.loads((packed_root / f"{split}_index.json").read_text(encoding="utf-8"))
        by_source = defaultdict(Counter)
        for shard in payload["shards"]:
            source = shard["source"]
            by_source[source]["sequences"] += int(shard["rows"])
            by_source[source]["nonpad_tokens"] += int(shard["nonpad_tokens"])
            by_source[source]["capacity"] += int(shard["rows"]) * config.sequence_length
            by_source[source]["documents"] += int(shard.get("documents", 0))
            by_source[source]["multi_document_sequences"] += int(shard.get("multi_document_sequences", 0))
            by_source[source]["truncated_sequences"] += int(shard.get("truncated_sequences", 0))
        report["packing"][split] = {
            source: {
                **dict(values),
                "packing_efficiency": values["nonpad_tokens"] / max(1, values["capacity"]),
                "average_nonpadding_tokens": values["nonpad_tokens"] / max(1, values["sequences"]),
                "average_documents_per_sequence": values["documents"] / max(1, values["sequences"]),
                "multiple_document_sequence_fraction": values["multi_document_sequences"] / max(1, values["sequences"]),
                "truncated_sequence_fraction": values["truncated_sequences"] / max(1, values["sequences"]),
            }
            for source, values in by_source.items()
        }
    json_path = reports_root / "phase2_dataset_audit.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = reports_root / "phase2_manual_review.csv"
    if not manual_rows:
        raise RuntimeError("Manual audit sampling produced zero rows")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manual_rows[0]))
        writer.writeheader()
        writer.writerows(manual_rows)
    md = ["# Phase-2 dataset audit", "", f"Planned token positions: **{config.total_token_positions:,}**", ""]
    for source, values in report["sources"].items():
        md.extend([
            f"## {source}",
            f"- Deduplicated documents: {values['deduplicated_documents']:,}",
            f"- Deduplicated tokens: {values['deduplicated_tokens']:,}",
            f"- Median / p90 / p99 tokens: {values['median_token_length']:.0f} / {values['p90_token_length']:.0f} / {values['p99_token_length']:.0f}",
            "",
        ])
    md.extend(["## Manual review", f"Review `{csv_path}` and label each row PASS, MINOR_NOISE, or REJECT."])
    (reports_root / "phase2_dataset_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Audit JSON: {json_path}")
    print(f"Manual review CSV: {csv_path}")


if __name__ == "__main__":
    main()
