#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
if [[ -e STOP_TRAINING ]]; then
  echo "STOP_TRAINING exists. Remove it only after confirming no trainer is shutting down." >&2
  exit 1
fi
rm -rf runs/smoke
bangla-diffusion-doctor --require-4090
RUN_HF_INTEGRATION=1 python -m pytest
accelerate launch --num_processes 1 --mixed_precision bf16 \
  -m bangla_diffusion.train --config configs/smoke.toml
bangla-diffusion-sample \
  --model runs/smoke/final \
  --prompt "বাংলাদেশের রাজধানী" \
  --length 16 \
  --steps 16 \
  --device cuda
bangla-diffusion-evaluate \
  --model runs/smoke/final \
  --config configs/smoke.toml \
  --mask-rates 0.5 \
  --batches 1 \
  --batch-size 2 \
  --device cuda
