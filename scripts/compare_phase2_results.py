from __future__ import annotations

import argparse
import json
from pathlib import Path

from bangla_diffusion.phase2_config import curriculum_stage, load_phase2_config


def get(value, *path):
    for key in path:
        value = value[key]
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the 12k baseline with the 500-step Phase-2 pilot")
    parser.add_argument("--config", default="configs/phase2_10k.json")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--output", default="runs/banglabert-mdlm-phase2-10k/pilot_comparison.md")
    args = parser.parse_args()
    config = load_phase2_config(args.config)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    pilot = json.loads(Path(args.pilot).read_text(encoding="utf-8"))
    checks = []

    def check(name, before, after, rule, passed, *, gating=True):
        checks.append((name, before, after, rule, passed, gating))

    local_before = get(baseline, "reconstruction", "count_1", "top1_accuracy")
    local_after = get(pilot, "reconstruction", "count_1", "top1_accuracy")
    check("Single-token accuracy", local_before, local_after, "drop <= 0.01", local_after >= local_before - 0.01)
    for domain in ("news", "nctb"):
        before = get(baseline, "domains", domain, "top1_accuracy")
        after = get(pilot, "domains", domain, "top1_accuracy")
        check(f"{domain} validation accuracy", before, after, "drop <= 0.01", after >= before - 0.01)
    suffix_before = get(baseline, "continuation", "8", "suffix_token_accuracy")
    suffix_after = get(pilot, "continuation", "8", "suffix_token_accuracy")
    check("8-token suffix accuracy", suffix_before, suffix_after, "no decrease", suffix_after >= suffix_before)
    loop_before = get(baseline, "generation", "loop_generation_rate")
    loop_after = get(pilot, "generation", "loop_generation_rate")
    check("Loop-generation rate", loop_before, loop_after, "no increase", loop_after <= loop_before)
    sep_after = get(pilot, "generation", "sep_production_rate")
    pilot_global_step = config.baseline_global_step + 500
    suffix_probability = float(curriculum_stage(config, pilot_global_step)["probabilities"]["suffix"])
    sep_is_gating = suffix_probability > 0.0
    sep_rule = "> 0" if sep_is_gating else "informational: configured suffix probability is 0 before step 13,000"
    check("Open-generation SEP rate", 0.0, sep_after, sep_rule, sep_after > 0.0, gating=sep_is_gating)

    lines = ["# Phase-2 pilot comparison", "", "| Check | Baseline | Pilot | Rule | Status |", "|---|---:|---:|---|---|"]
    for name, before, after, rule, passed, gating in checks:
        status = ("PASS" if passed else "REVIEW") if gating else "INFO"
        lines.append(f"| {name} | {before:.4f} | {after:.4f} | {rule} | {status} |")
    overall = all(passed for *_, passed, gating in checks if gating)
    lines.extend(["", f"**Overall automatic gate: {'PASS' if overall else 'REVIEW REQUIRED'}**", "", "This gate is deliberately conservative. Also inspect the saved qualitative generations and manual data audit before launching the full run."])
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
