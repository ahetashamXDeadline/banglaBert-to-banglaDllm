from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from bangla_diffusion.normalization import get_normalizer


@dataclass(frozen=True)
class ClozeTest:
    category: str
    template: str
    gold: str


TESTS = [
    ClozeTest("factual", "বাংলাদেশের রাজধানী {mask} ।", "ঢাকা"),
    ClozeTest("factual", "বাংলাদেশের জাতীয় ভাষা {mask} ।", "বাংলা"),
    ClozeTest("factual", "বাংলাদেশের জাতীয় ফুল {mask} ।", "শাপলা"),
    ClozeTest("factual", "বাংলাদেশের জাতীয় পাখি {mask} ।", "দোয়েল"),
    ClozeTest("factual", "বাংলাদেশ স্বাধীন হয় {mask} সালে ।", "১৯৭১"),
    ClozeTest("factual", "ভাষা আন্দোলন হয় {mask} সালে ।", "১৯৫২"),
    ClozeTest("factual", "রবীন্দ্রনাথ ঠাকুর একজন {mask} ছিলেন ।", "কবি"),
    ClozeTest(
        "factual",
        "কাজী নজরুল ইসলাম বাংলাদেশের জাতীয় {mask} ।",
        "কবি",
    ),

    ClozeTest("math", "দুই আর দুই সমান {mask} ।", "চার"),
    ClozeTest("math", "পাঁচ থেকে দুই বিয়োগ করলে থাকে {mask} ।", "তিন"),
    ClozeTest("math", "তিন গুণ দুই সমান {mask} ।", "ছয়"),
    ClozeTest("math", "দশ ভাগ দুই সমান {mask} ।", "পাঁচ"),
    ClozeTest("math", "একটি ত্রিভুজের {mask} টি বাহু ।", "তিন"),
    ClozeTest("math", "এক ডজনে {mask} টি বস্তু থাকে ।", "বারো"),

    ClozeTest(
        "science",
        "মানুষ শ্বাস নেওয়ার সময় {mask} গ্রহণ করে ।",
        "অক্সিজেন",
    ),
    ClozeTest("science", "পৃথিবী {mask} চারদিকে ঘোরে ।", "সূর্যের"),
    ClozeTest("science", "বরফ গলে {mask} হয় ।", "পানি"),
    ClozeTest(
        "science",
        "উদ্ভিদ {mask} প্রক্রিয়ায় খাদ্য তৈরি করে ।",
        "সালোকসংশ্লেষণ",
    ),
    ClozeTest("science", "সূর্য একটি {mask} ।", "নক্ষত্র"),
    ClozeTest(
        "science",
        "পানি হাইড্রোজেন ও {mask} দিয়ে গঠিত ।",
        "অক্সিজেন",
    ),

    ClozeTest("language", "সুখ শব্দের বিপরীত শব্দ {mask} ।", "দুঃখ"),
    ClozeTest("language", "জল শব্দের সমার্থক শব্দ {mask} ।", "পানি"),
    ClozeTest("language", "বাংলা বর্ণমালার প্রথম অক্ষর {mask} ।", "অ"),
    ClozeTest("language", "দিনের পরে {mask} আসে ।", "রাত"),
    ClozeTest("language", "সোমবারের পরের দিন {mask} ।", "মঙ্গলবার"),

    ClozeTest("control", "আমি প্রতিদিন স্কুলে {mask} ।", "যাই"),
    ClozeTest("control", "সে বই {mask} ।", "পড়ে"),
    ClozeTest("control", "আমরা সবাই মিলে কাজ {mask} ।", "করি"),
    ClozeTest(
        "control",
        "সুস্থ থাকতে নিয়মিত ব্যায়াম {mask} ।",
        "করা",
    ),
    ClozeTest(
        "control",
        "দেশের উন্নয়নে শিক্ষা গুরুত্বপূর্ণ {mask} পালন করে ।",
        "ভূমিকা",
    ),
]


DEFAULT_MODELS = [
    (
        "original_banglabert_generator",
        "csebuetnlp/banglabert_generator",
    ),
    (
        "step_12000_baseline",
        r".\runs\banglabert-mdlm\step-12000-baseline",
    ),
    (
        "step_18000",
        r".\runs\banglabert-mdlm-phase2-10k\step-18000\model",
    ),
    (
        "step_22000",
        r".\runs\banglabert-mdlm-phase2-10k\step-22000\model",
    ),
]


def format_token(tokenizer: Any, token_id: int) -> dict[str, Any]:
    raw = tokenizer.convert_ids_to_tokens(token_id)
    decoded = tokenizer.decode(
        [token_id],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=True,
    ).strip()

    return {
        "token_id": token_id,
        "raw_token": raw,
        "decoded": decoded,
    }


def gold_token_id(tokenizer: Any, gold: str) -> tuple[int | None, list[int]]:
    ids = list(
        tokenizer(
            gold,
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
    )

    if len(ids) != 1:
        return None, ids

    return int(ids[0]), ids


@torch.inference_mode()
def evaluate_model(
    *,
    name: str,
    model_path: str,
    device: str,
    top_k: int,
) -> dict[str, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(
        model_path,
        dtype=dtype,
    ).to(device).eval()

    if tokenizer.mask_token_id is None:
        raise ValueError(f"{name}: tokenizer has no MASK token")

    normalize = get_normalizer("banglabert")
    rows: list[dict[str, Any]] = []

    for test_id, test in enumerate(TESTS, 1):
        sentence = test.template.format(mask=tokenizer.mask_token)
        sentence = normalize(sentence)

        encoding = tokenizer(
            sentence,
            add_special_tokens=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        mask_positions = (
            input_ids[0]
            .eq(tokenizer.mask_token_id)
            .nonzero(as_tuple=False)
            .flatten()
        )

        if mask_positions.numel() != 1:
            raise RuntimeError(
                f"{name}, test {test_id}: expected exactly one MASK, "
                f"found {mask_positions.numel()} in {sentence!r}"
            )

        mask_index = int(mask_positions.item())
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).logits[0, mask_index].float()

        probabilities = logits.softmax(dim=-1)
        values, indices = probabilities.topk(
            min(top_k, probabilities.numel())
        )

        predictions = []
        for probability, token_id in zip(
            values.tolist(),
            indices.tolist(),
        ):
            token = format_token(tokenizer, int(token_id))
            token["probability"] = float(probability)
            predictions.append(token)

        expected_id, expected_pieces = gold_token_id(
            tokenizer,
            test.gold,
        )

        compatible = expected_id is not None
        expected_probability = None
        expected_rank = None
        reciprocal_rank = None
        correct = None

        if compatible:
            expected_probability = float(
                probabilities[expected_id].item()
            )

            order = torch.argsort(logits, descending=True)
            rank_position = (
                order.eq(expected_id)
                .nonzero(as_tuple=False)
                .flatten()
            )

            if rank_position.numel() == 1:
                expected_rank = int(rank_position.item()) + 1
                reciprocal_rank = 1.0 / expected_rank

            correct = int(indices[0].item()) == expected_id

        rows.append(
            {
                "test_id": test_id,
                "category": test.category,
                "prompt": sentence,
                "mask_index": mask_index,
                "gold": test.gold,
                "gold_piece_ids": expected_pieces,
                "gold_pieces": tokenizer.convert_ids_to_tokens(
                    expected_pieces
                ),
                "strictly_compatible": compatible,
                "gold_probability": expected_probability,
                "gold_rank": expected_rank,
                "reciprocal_rank": reciprocal_rank,
                "top1_correct": correct,
                "top_predictions": predictions,
            }
        )

    compatible_rows = [
        row for row in rows if row["strictly_compatible"]
    ]

    category_summary = {}

    for category in sorted({test.category for test in TESTS}):
        category_rows = [
            row
            for row in compatible_rows
            if row["category"] == category
        ]

        category_summary[category] = {
            "compatible_tests": len(category_rows),
            "accuracy": (
                mean(
                    float(row["top1_correct"])
                    for row in category_rows
                )
                if category_rows
                else None
            ),
            "mean_gold_probability": (
                mean(
                    float(row["gold_probability"])
                    for row in category_rows
                )
                if category_rows
                else None
            ),
            "mean_reciprocal_rank": (
                mean(
                    float(row["reciprocal_rank"])
                    for row in category_rows
                    if row["reciprocal_rank"] is not None
                )
                if category_rows
                else None
            ),
        }

    top1_counts = Counter(
        row["top_predictions"][0]["raw_token"]
        for row in rows
    )
    most_common_token, most_common_count = top1_counts.most_common(1)[0]

    summary = {
        "tests": len(rows),
        "compatible_tests": len(compatible_rows),
        "incompatible_tests": len(rows) - len(compatible_rows),
        "accuracy": (
            mean(
                float(row["top1_correct"])
                for row in compatible_rows
            )
            if compatible_rows
            else None
        ),
        "mean_gold_probability": (
            mean(
                float(row["gold_probability"])
                for row in compatible_rows
            )
            if compatible_rows
            else None
        ),
        "mean_reciprocal_rank": (
            mean(
                float(row["reciprocal_rank"])
                for row in compatible_rows
                if row["reciprocal_rank"] is not None
            )
            if compatible_rows
            else None
        ),
        "unique_top1_tokens": len(top1_counts),
        "most_common_top1_token": most_common_token,
        "most_common_top1_count": most_common_count,
        "template_collapse_rate": most_common_count / len(rows),
        "top1_frequency": dict(top1_counts.most_common()),
        "categories": category_summary,
    }

    del model

    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": name,
        "model_path": model_path,
        "tokenizer_class": type(tokenizer).__name__,
        "summary": summary,
        "rows": rows,
    }


def render_text(results: list[dict[str, Any]]) -> str:
    lines = [
        "CHECKPOINT SINGLE-MASK CLOZE COMPARISON",
        "=" * 100,
        "This is a one-mask diagnostic, not free generation.",
        "",
    ]

    for result in results:
        summary = result["summary"]

        lines.extend(
            [
                f"MODEL: {result['name']}",
                f"PATH: {result['model_path']}",
                f"TOKENIZER: {result['tokenizer_class']}",
                f"COMPATIBLE: {summary['compatible_tests']}",
                f"INCOMPATIBLE: {summary['incompatible_tests']}",
                f"ACCURACY: {summary['accuracy']}",
                f"MEAN GOLD PROBABILITY: "
                f"{summary['mean_gold_probability']}",
                f"MEAN RECIPROCAL RANK: "
                f"{summary['mean_reciprocal_rank']}",
                f"UNIQUE TOP-1 TOKENS: "
                f"{summary['unique_top1_tokens']}",
                f"MOST COMMON TOP-1: "
                f"{summary['most_common_top1_token']} "
                f"({summary['most_common_top1_count']})",
                f"TEMPLATE COLLAPSE RATE: "
                f"{summary['template_collapse_rate']}",
                "",
                "CATEGORY SUMMARY:",
            ]
        )

        for category, values in summary["categories"].items():
            lines.append(
                f"  {category}: "
                f"n={values['compatible_tests']}, "
                f"accuracy={values['accuracy']}, "
                f"gold_probability={values['mean_gold_probability']}, "
                f"MRR={values['mean_reciprocal_rank']}"
            )

        lines.extend(["", "-" * 100, ""])

    lines.extend(
        [
            "SIDE-BY-SIDE PREDICTIONS",
            "=" * 100,
        ]
    )

    for test_id, test in enumerate(TESTS, 1):
        lines.extend(
            [
                "",
                f"TEST {test_id:02d}",
                f"CATEGORY: {test.category}",
                f"TEMPLATE: {test.template}",
                f"GOLD: {test.gold}",
            ]
        )

        for result in results:
            row = result["rows"][test_id - 1]
            top = row["top_predictions"][0]

            top5 = ", ".join(
                (
                    f"{prediction['raw_token']}"
                    f"={prediction['probability']:.6f}"
                )
                for prediction in row["top_predictions"]
            )

            lines.extend(
                [
                    f"  MODEL: {result['name']}",
                    f"    PROMPT: {row['prompt']}",
                    f"    TOP-1: {top['raw_token']} "
                    f"({top['decoded']!r}) "
                    f"p={top['probability']:.6f}",
                    f"    GOLD COMPATIBLE: "
                    f"{row['strictly_compatible']}",
                    f"    GOLD PIECES: {row['gold_pieces']}",
                    f"    GOLD PROBABILITY: "
                    f"{row['gold_probability']}",
                    f"    GOLD RANK: {row['gold_rank']}",
                    f"    CORRECT: {row['top1_correct']}",
                    f"    TOP-{len(row['top_predictions'])}: {top5}",
                ]
            )

    return "\n".join(lines) + "\n"


def model_available(path: str) -> bool:
    candidate = Path(path)

    if path.startswith(".") or candidate.is_absolute():
        return candidate.exists()

    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare checkpoints using single-mask Bengali cloze tests"
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--json-output",
        default="checkpoint_cloze_comparison.json",
    )
    parser.add_argument(
        "--text-output",
        default="checkpoint_cloze_comparison.txt",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    device = (
        "cuda"
        if args.device == "cuda"
        or (
            args.device == "auto"
            and torch.cuda.is_available()
        )
        else "cpu"
    )

    results = []
    failures = []

    for name, path in DEFAULT_MODELS:
        if not model_available(path):
            failures.append(
                {
                    "name": name,
                    "model_path": path,
                    "error": "local path does not exist",
                }
            )
            print(f"SKIP: {name}: local path does not exist")
            continue

        print(f"LOADING: {name}: {path}")

        try:
            result = evaluate_model(
                name=name,
                model_path=path,
                device=device,
                top_k=args.top_k,
            )
        except Exception as error:
            failures.append(
                {
                    "name": name,
                    "model_path": path,
                    "error": repr(error),
                }
            )
            print(f"FAILED: {name}: {error}")
            continue

        results.append(result)
        print(
            f"DONE: {name}: "
            f"accuracy={result['summary']['accuracy']}, "
            f"compatible={result['summary']['compatible_tests']}"
        )

    payload = {
        "device": device,
        "top_k": args.top_k,
        "successful_models": len(results),
        "failed_models": failures,
        "results": results,
    }

    Path(args.json_output).write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    Path(args.text_output).write_text(
        render_text(results),
        encoding="utf-8",
    )

    print(f"JSON: {Path(args.json_output).resolve()}")
    print(f"TEXT: {Path(args.text_output).resolve()}")


if __name__ == "__main__":
    main()