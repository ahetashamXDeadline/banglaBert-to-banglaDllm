from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import load_config
from .data import make_datasets
from .diffusion import (
    MaskedDiffusionCollator,
    as_diffusion_batch,
    diffusion_loss,
    masked_accuracy,
)


@torch.inference_mode()
def evaluate_mask_rates(
    model,
    tokenizer,
    validation_data,
    *,
    rates: list[float],
    batches: int,
    batch_size: int,
    seed: int,
    device: str,
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    model.eval()
    for rate in rates:
        collator = MaskedDiffusionCollator(
            tokenizer, fixed_mask_rate=rate, seed=seed
        )
        loader = DataLoader(
            validation_data,
            batch_size=batch_size,
            collate_fn=collator,
            num_workers=0,
            drop_last=False,
        )
        loss_sum = 0.0
        correct_sum = 0
        token_sum = 0
        seen = 0
        for batch in loader:
            batch = as_diffusion_batch(batch).to(device)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=device == "cuda",
            ):
                logits = model(**batch.model_inputs()).logits
                loss = diffusion_loss(logits, batch, "masked_ce")
            correct, total = masked_accuracy(logits, batch.labels)
            loss_sum += float(loss) * total
            correct_sum += correct
            token_sum += total
            seen += 1
            if seen >= batches:
                break
        if seen == 0 or token_sum == 0:
            raise RuntimeError(
                f"Validation produced no masked tokens at rate {rate}; increase "
                "--batches or use a larger mask rate"
            )
        results[f"{rate:.2f}"] = {
            "masked_cross_entropy": loss_sum / token_sum,
            "masked_accuracy": correct_sum / token_sum,
            "masked_tokens": float(token_sum),
            "batches": float(seen),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained checkpoint at reproducible mask rates"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mask-rates", nargs="+", type=float, default=[0.15, 0.5, 0.9])
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()
    if args.batches < 1 or args.batch_size < 1:
        parser.error("--batches and --batch-size must be positive")
    if any(not 0.0 < rate <= 1.0 for rate in args.mask_rates):
        parser.error("all --mask-rates must be in (0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = (
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(
        args.model, dtype=dtype
    ).to(device)
    config = load_config(args.config)
    _, validation_data = make_datasets(config.data, tokenizer)
    results = evaluate_mask_rates(
        model,
        tokenizer,
        validation_data,
        rates=args.mask_rates,
        batches=args.batches,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
    )
    rendered = json.dumps(results, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
