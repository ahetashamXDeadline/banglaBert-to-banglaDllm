from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from bangla_diffusion.phase2_config import load_phase2_config


def run(*arguments: str) -> None:
    print("+", " ".join(arguments))
    subprocess.run(arguments, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the auditable 500-update Phase-2 pilot")
    parser.add_argument("--config", default="configs/phase2_10k.json")
    args = parser.parse_args()
    config = load_phase2_config(args.config)
    initial = config.model_initialization_path()
    run_dir = config.resolve_path(config.section("paths")["run_dir"])
    baseline_report = run_dir / "evaluation_step_12000.json"
    pilot_checkpoint = run_dir / "step-12500"
    pilot_report = run_dir / "evaluation_step_12500.json"
    python = sys.executable
    run(python, "-m", "bangla_diffusion.doctor_phase2", "--config", args.config, "--require-data")
    run(python, "-m", "bangla_diffusion.evaluate_phase2", "--config", args.config, "--model", str(initial), "--output", str(baseline_report), "--device", "cuda")
    run(python, "-m", "bangla_diffusion.train_phase2", "--config", args.config, "--stop-after-phase-step", "500")
    run(python, "-m", "bangla_diffusion.evaluate_phase2", "--config", args.config, "--model", str(pilot_checkpoint / "model"), "--output", str(pilot_report), "--device", "cuda")
    run(python, "-m", "bangla_diffusion.train_phase2", "--config", args.config, "--resume", str(pilot_checkpoint), "--verify-resume-only")
    print("Pilot complete. Review the two evaluation JSON files before continuing.")


if __name__ == "__main__":
    main()
