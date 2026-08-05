from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ModelConfig
from .model import load_banglabert_mlm


def main() -> None:
    defaults = ModelConfig()
    parser = argparse.ArgumentParser(
        description="Audit and save the BanglaBERT diffusion initialization"
    )
    parser.add_argument("--source", default=defaults.base_model)
    parser.add_argument("--revision", default=defaults.revision)
    parser.add_argument("--output", default="converted/banglabert-diffusion-init")
    args = parser.parse_args()

    tokenizer, model, report = load_banglabert_mlm(
        args.source, revision=args.revision, trust_remote_code=False
    )
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)
    (destination / "conversion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Saved {report['parameter_count']:,} audited parameters to {destination}. "
        f"Mode: {report['conversion_mode']}"
    )


if __name__ == "__main__":
    main()
