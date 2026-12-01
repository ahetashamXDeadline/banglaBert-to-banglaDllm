from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import torch

from .phase2_config import SOURCE_NAMES, load_phase2_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the complete BanglaBERT Phase-2 setup")
    parser.add_argument("--config", default="configs/phase2_10k.json")
    parser.add_argument("--require-data", action="store_true")
    parser.add_argument("--check-hf-access", action="store_true")
    args = parser.parse_args()
    config = load_phase2_config(args.config)
    print(f"Python: {platform.python_version()} ({platform.platform()})")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"Resolved sequence length: {config.sequence_length}")
    print(f"Effective batch size: {config.effective_batch_size}")
    print(f"Planned token positions: {config.total_token_positions:,}")
    model_path = config.model_initialization_path()
    print(f"Phase-1 model initialization: {model_path}")

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForMaskedLM.from_pretrained(model_path)
    required = {
        "mask_token_id": tokenizer.mask_token_id,
        "cls_token_id": tokenizer.cls_token_id,
        "sep_token_id": tokenizer.sep_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    missing = [key for key, value in required.items() if value is None]
    if missing:
        raise SystemExit(f"ERROR: tokenizer is missing {missing}")
    if len(tokenizer) != int(model.config.vocab_size):
        raise SystemExit("ERROR: tokenizer/model vocabulary mismatch")
    if config.sequence_length > int(model.config.max_position_embeddings):
        raise SystemExit("ERROR: sequence length exceeds model positions")
    print(f"Tokenizer vocabulary: {len(tokenizer):,}")
    print(f"Special token IDs: {required}")

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA is unavailable")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("ERROR: BF16 is unsupported")
    properties = torch.cuda.get_device_properties(0)
    print(f"GPU: {properties.name}, {properties.total_memory / 1024**3:.1f} GiB")

    if args.check_hf_access:
        token_name = config.values["hf_token_env"]
        if not os.environ.get(token_name):
            raise SystemExit(f"ERROR: {token_name} is not set")
        from .dataset_sources import inspect_source_schemas

        inspect_source_schemas(config, sample_rows=20)
        print("Hugging Face gated-dataset access: OK")

    if args.require_data:
        packed_root = config.resolve_path(config.section("paths")["packed"])
        for split in ("train", "validation"):
            index = packed_root / f"{split}_index.json"
            if not index.exists():
                raise SystemExit(f"ERROR: missing packed index {index}")
            payload = json.loads(index.read_text(encoding="utf-8"))
            found = {item["source"] for item in payload.get("shards", [])}
            missing_sources = set(SOURCE_NAMES) - found
            if missing_sources:
                raise SystemExit(f"ERROR: {split} packed data misses {sorted(missing_sources)}")
            for shard in payload["shards"]:
                if not Path(shard["path"]).exists():
                    raise SystemExit(f"ERROR: missing packed shard {shard['path']}")
        print("Packed train/validation data: OK")
    print("OK: Phase-2 preflight passed")


if __name__ == "__main__":
    main()
