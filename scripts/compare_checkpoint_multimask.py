"""Compare checkpoints on simultaneous multi-mask Bangla cloze tasks.

All masks in an example are predicted from the same model forward pass. This is
not iterative diffusion sampling and later predictions cannot see other
predicted tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


TASKS = [
    ("factual", "বাংলাদেশের রাজধানীর নাম {mask} ।", "ঢাকা শহর"),
    ("factual", "বাংলাদেশ স্বাধীন হয় {mask} ।", "১৯৭১ সালে"),
    ("factual", "ভাষা আন্দোলন সংঘটিত হয় {mask} ।", "১৯৫২ সালে"),
    ("factual", "কাজী নজরুল ইসলাম বাংলাদেশের {mask} ।", "জাতীয় কবি"),
    ("factual", "রবীন্দ্রনাথ ঠাকুর ছিলেন একজন {mask} ।", "বাঙালি কবি"),
    ("factual", "জাতীয় স্মৃতিসৌধ অবস্থিত {mask} ।", "ঢাকার সাভারে"),
    ("factual", "বাংলাদেশের জাতীয় পতাকার রং {mask} ।", "সবুজ ও লাল"),
    ("factual", "পদ্মা বাংলাদেশের একটি {mask} ।", "প্রধান নদী"),

    ("science", "মানুষ শ্বাস নেওয়ার সময় {mask} গ্রহণ করে ।", "অক্সিজেন গ্যাস"),
    ("science", "উদ্ভিদ সূর্যের আলো ব্যবহার করে {mask} তৈরি করে ।", "নিজের খাদ্য"),
    ("science", "পানি গঠিত হয় {mask} দিয়ে ।", "হাইড্রোজেন ও অক্সিজেন"),
    ("science", "পৃথিবী সূর্যের চারদিকে {mask} ।", "পরিভ্রমণ করে"),
    ("science", "সূর্য একটি {mask} ।", "উজ্জ্বল নক্ষত্র"),
    ("science", "বরফ গলে {mask} হয় ।", "তরল পানি"),

    ("math", "দুই আর দুই যোগ করলে {mask} ।", "চার হয়"),
    ("math", "পাঁচ থেকে দুই বিয়োগ করলে {mask} ।", "তিন থাকে"),
    ("math", "তিন গুণ দুই সমান {mask} ।", "ছয় হয়"),
    ("math", "দশ ভাগ দুই সমান {mask} ।", "পাঁচ হয়"),
    ("math", "এক ডজন সমান {mask} ।", "বারোটি বস্তু"),
    ("math", "ত্রিভুজের বাহুর সংখ্যা {mask} ।", "তিনটি হয়"),

    ("language", "আমি প্রতিদিন সকালে {mask} ।", "স্কুলে যাই"),
    ("language", "সে মনোযোগ দিয়ে {mask} ।", "বই পড়ে"),
    ("language", "তারা মাঠে {mask} ।", "ফুটবল খেলছে"),
    ("language", "মা রান্নাঘরে {mask} ।", "খাবার রান্না করছেন"),
    ("language", "আজ আকাশে {mask} ।", "কালো মেঘ"),
    ("language", "বৃষ্টির পরে রাস্তাটি {mask} ।", "ভিজে গেছে"),

    ("context", "স্বাস্থ্য ভালো রাখতে নিয়মিত {mask} ।", "ব্যায়াম করতে হবে"),
    ("context", "পরিবেশ রক্ষার জন্য বেশি করে {mask} ।", "গাছ লাগাতে হবে"),
    ("context", "শিক্ষা মানুষের {mask} ।", "জ্ঞান বৃদ্ধি করে"),
    ("context", "কৃষি বাংলাদেশের অর্থনীতিতে {mask} ।", "গুরুত্বপূর্ণ ভূমিকা রাখে"),
]


def parse_model(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=PATH for --model")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Use non-empty NAME=PATH")
    return name.strip(), path.strip()


def clean_token(token: str) -> str:
    return token.replace("##", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", action="append", type=parse_model, required=True,
        help="Repeat as --model NAME=PATH",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="multimask_checkpoint_report.txt")
    parser.add_argument("--json-output", default="multimask_checkpoint_report.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")

    all_results: dict[str, dict] = {}
    # Load and release checkpoints one at a time so the comparison fits on one GPU.
    for name, model_path in args.model:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForMaskedLM.from_pretrained(model_path).to(args.device).eval()
        if tokenizer.mask_token_id is None:
            raise RuntimeError(f"{name}: tokenizer has no mask token")
        rows = []
        for index, (category, template, gold) in enumerate(TASKS, 1):
            gold_ids = tokenizer.encode(gold, add_special_tokens=False)
            if len(gold_ids) < 2:
                rows.append({
                    "index": index, "category": category, "template": template,
                    "gold": gold, "compatible": False,
                    "reason": "gold tokenized to fewer than two tokens",
                    "gold_pieces": tokenizer.convert_ids_to_tokens(gold_ids),
                })
                continue

            masks = " ".join([tokenizer.mask_token] * len(gold_ids))
            prompt = template.format(mask=masks)
            encoded = tokenizer(prompt, return_tensors="pt")
            mask_positions = (encoded["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mask_positions) != len(gold_ids):
                rows.append({
                    "index": index, "category": category, "template": template,
                    "gold": gold, "prompt": prompt, "compatible": False,
                    "reason": f"found {len(mask_positions)} masks for {len(gold_ids)} gold tokens",
                    "gold_pieces": tokenizer.convert_ids_to_tokens(gold_ids),
                })
                continue

            inputs = {key: value.to(args.device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = model(**inputs).logits[0, mask_positions]
                probabilities = torch.softmax(logits.float(), dim=-1)

            predicted_ids = probabilities.argmax(dim=-1).tolist()
            predicted_pieces = tokenizer.convert_ids_to_tokens(predicted_ids)
            gold_pieces = tokenizer.convert_ids_to_tokens(gold_ids)
            predicted_text = tokenizer.decode(predicted_ids, skip_special_tokens=True).strip()
            token_correct = [int(p == g) for p, g in zip(predicted_ids, gold_ids)]
            position_details = []
            gold_probabilities = []
            reciprocal_ranks = []

            for position, gold_id in enumerate(gold_ids):
                probs = probabilities[position]
                gold_probability = float(probs[gold_id].item())
                rank = int((probs > probs[gold_id]).sum().item()) + 1
                top_prob, top_id = torch.topk(probs, k=5)
                top_tokens = tokenizer.convert_ids_to_tokens(top_id.tolist())
                top5 = [
                    {"token": clean_token(tok), "piece": tok, "probability": float(prob)}
                    for tok, prob in zip(top_tokens, top_prob.tolist())
                ]
                gold_probabilities.append(gold_probability)
                reciprocal_ranks.append(1.0 / rank)
                position_details.append({
                    "position": position + 1,
                    "gold_piece": gold_pieces[position],
                    "predicted_piece": predicted_pieces[position],
                    "correct": bool(token_correct[position]),
                    "gold_probability": gold_probability,
                    "gold_rank": rank,
                    "top5": top5,
                })

            geometric_gold_probability = math.exp(
                sum(math.log(max(p, 1e-30)) for p in gold_probabilities) / len(gold_probabilities)
            )
            rows.append({
                "index": index, "category": category, "template": template,
                "prompt": prompt, "gold": gold, "gold_pieces": gold_pieces,
                "compatible": True, "mask_count": len(gold_ids),
                "prediction": predicted_text, "predicted_pieces": predicted_pieces,
                "exact_match": predicted_ids == gold_ids,
                "token_accuracy": sum(token_correct) / len(token_correct),
                "geometric_gold_probability": geometric_gold_probability,
                "mean_reciprocal_rank": sum(reciprocal_ranks) / len(reciprocal_ranks),
                "positions": position_details,
            })

        compatible = [row for row in rows if row["compatible"]]
        by_category = defaultdict(list)
        for row in compatible:
            by_category[row["category"]].append(row)

        def summarize(items: list[dict]) -> dict:
            total_tokens = sum(item["mask_count"] for item in items)
            correct_tokens = sum(item["token_accuracy"] * item["mask_count"] for item in items)
            return {
                "examples": len(items),
                "exact_match": sum(item["exact_match"] for item in items) / max(len(items), 1),
                "token_accuracy": correct_tokens / max(total_tokens, 1),
                "mean_geometric_gold_probability": sum(item["geometric_gold_probability"] for item in items) / max(len(items), 1),
                "mean_reciprocal_rank": sum(item["mean_reciprocal_rank"] for item in items) / max(len(items), 1),
            }

        outputs = Counter(row["prediction"] for row in compatible)
        all_results[name] = {
            "path": model_path,
            "tokenizer": type(tokenizer).__name__,
            "compatible": len(compatible),
            "incompatible": len(rows) - len(compatible),
            "summary": summarize(compatible),
            "category_summary": {cat: summarize(items) for cat, items in sorted(by_category.items())},
            "unique_predictions": len(outputs),
            "most_common_prediction": outputs.most_common(1)[0] if outputs else None,
            "results": rows,
        }

        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    Path(args.json_output).write_text(
        json.dumps({"mode": "single_forward_simultaneous_masks", "models": all_results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "CHECKPOINT SIMULTANEOUS MULTI-MASK COMPARISON",
        "=" * 100,
        "Every masked position is predicted in ONE forward pass.",
        "Predicted mask tokens are NOT inserted and refined iteratively.",
        "Therefore this measures multi-position MLM knowledge, not free-generation quality.",
        "",
    ]
    for name, data in all_results.items():
        summary = data["summary"]
        lines += [
            f"MODEL: {name}", f"PATH: {data['path']}", f"TOKENIZER: {data['tokenizer']}",
            f"COMPATIBLE: {data['compatible']}", f"INCOMPATIBLE: {data['incompatible']}",
            f"EXACT-MATCH ACCURACY: {summary['exact_match']:.6f}",
            f"MASK-TOKEN ACCURACY: {summary['token_accuracy']:.6f}",
            f"MEAN GOLD GEOMETRIC PROBABILITY: {summary['mean_geometric_gold_probability']:.6f}",
            f"MEAN RECIPROCAL RANK: {summary['mean_reciprocal_rank']:.6f}",
            f"UNIQUE PREDICTIONS: {data['unique_predictions']}",
            f"MOST COMMON PREDICTION: {data['most_common_prediction']}",
            "CATEGORY SUMMARY:",
        ]
        for category, values in data["category_summary"].items():
            lines.append(
                f"  {category}: n={values['examples']}, exact={values['exact_match']:.4f}, "
                f"token_accuracy={values['token_accuracy']:.4f}, "
                f"gold_probability={values['mean_geometric_gold_probability']:.6f}, "
                f"MRR={values['mean_reciprocal_rank']:.6f}"
            )
        lines += ["", "-" * 100, ""]

    lines += ["SIDE-BY-SIDE PREDICTIONS", "=" * 100, ""]
    for task_index in range(1, len(TASKS) + 1):
        category, template, gold = TASKS[task_index - 1]
        lines += [f"TEST {task_index:02d}", f"CATEGORY: {category}", f"TEMPLATE: {template}", f"GOLD: {gold}"]
        for name, _ in args.model:
            row = all_results[name]["results"][task_index - 1]
            lines.append(f"  MODEL: {name}")
            if not row["compatible"]:
                lines.append(f"    INCOMPATIBLE: {row['reason']} | GOLD PIECES: {row['gold_pieces']}")
                continue
            lines += [
                f"    PROMPT: {row['prompt']}",
                f"    GOLD PIECES: {row['gold_pieces']}",
                f"    PREDICTION: {row['prediction']}",
                f"    PREDICTED PIECES: {row['predicted_pieces']}",
                f"    EXACT MATCH: {row['exact_match']}",
                f"    TOKEN ACCURACY: {row['token_accuracy']:.6f}",
                f"    GOLD GEOMETRIC PROBABILITY: {row['geometric_gold_probability']:.6f}",
                f"    MEAN RECIPROCAL RANK: {row['mean_reciprocal_rank']:.6f}",
            ]
            for position in row["positions"]:
                top5 = ", ".join(f"{x['piece']}={x['probability']:.6f}" for x in position["top5"])
                lines.append(
                    f"    POSITION {position['position']}: gold={position['gold_piece']} "
                    f"pred={position['predicted_piece']} correct={position['correct']} "
                    f"gold_p={position['gold_probability']:.6f} rank={position['gold_rank']} | TOP-5: {top5}"
                )
        lines.append("")

    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nTEXT REPORT: {args.output}")
    print(f"JSON REPORT: {args.json_output}")


if __name__ == "__main__":
    main()
