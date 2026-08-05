from __future__ import annotations

import argparse
import platform
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the CUDA training machine")
    parser.add_argument(
        "--require-4090",
        action="store_true",
        help="Fail unless an RTX 4090-class 24 GiB device is detected",
    )
    args = parser.parse_args()
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    try:
        import torch
        import transformers
        import accelerate
        import datasets
    except ImportError as error:
        raise SystemExit(
            f"Dependency missing: {error}. Run scripts/setup_windows.ps1 "
            "(Windows) or scripts/setup_4090.sh (Linux)."
        ) from error

    print(f"PyTorch: {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"Accelerate: {accelerate.__version__}")
    print(f"Datasets: {datasets.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    if torch.version.cuda is None:
        raise SystemExit(
            "ERROR: this is a CPU-only PyTorch build. Reinstall from the cu128 index."
        )
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA is not available")
    print(f"GPU count: {torch.cuda.device_count()}")
    has_target = False
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        memory = properties.total_memory / 1024**3
        print(
            f"GPU {index}: {properties.name}, {memory:.1f} GiB, "
            f"compute capability {properties.major}.{properties.minor}"
        )
        has_target |= "4090" in properties.name and memory >= 23.0
    if args.require_4090 and not has_target:
        raise SystemExit("ERROR: no RTX 4090-class device with at least 23 GiB found")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("ERROR: GPU/PyTorch build does not support BF16")

    left = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    right = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    result = left @ right
    if not torch.isfinite(result).all():
        raise SystemExit("ERROR: BF16 CUDA smoke operation returned non-finite values")
    print("OK: CUDA and BF16 smoke test passed")


if __name__ == "__main__":
    main()
