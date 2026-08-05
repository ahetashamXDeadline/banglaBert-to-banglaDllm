#!/usr/bin/env bash
set -euo pipefail

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required (use Python 3.10, 3.11, or 3.12)." >&2
  exit 1
fi

python3 - <<'PY'
import sys
if not ((3, 11) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit("Use Python 3.11 or 3.12.")
PY

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# CUDA 12.8 wheels support Ada (RTX 4090) and also avoid Blackwell-only wheel traps.
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev,banglabert]"

echo
echo "Environment installed. Activate it with: source .venv/bin/activate"
echo "Then verify the GPU with: bangla-diffusion-doctor"
