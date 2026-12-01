from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bangla_diffusion.phase2_config import load_phase2_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a protected copy of the 12k baseline")
    parser.add_argument("--config", default="configs/phase2_10k.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_phase2_config(args.config)
    baseline = config.section("baseline")
    source = config.resolve_path(baseline["source_checkpoint"])
    destination = config.resolve_path(baseline["protected_checkpoint"])
    if not source.is_dir():
        raise FileNotFoundError(f"Missing 12k checkpoint: {source}")
    if destination.exists():
        if not args.overwrite:
            print(f"Protected baseline already exists: {destination}")
            return
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    marker = {
        "source": str(source),
        "protected_copy": str(destination),
        "global_step": int(baseline["global_step"]),
        "note": "Do not overwrite. Phase 2 loads model weights from this checkpoint but uses a fresh optimizer/scheduler.",
    }
    (destination / "PHASE1_BASELINE.json").write_text(
        json.dumps(marker, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Protected baseline created: {destination}")


if __name__ == "__main__":
    main()
