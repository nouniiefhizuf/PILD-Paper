"""
Run Evaluation
==============
Evaluates one or all models across one or all prompt levels on PhysReason-800.

Usage
-----
# Single model, all prompts
python scripts/run_eval.py --model gpt-4o --prompts all --dataset data/physreason800.jsonl

# All models, specific prompt levels
python scripts/run_eval.py --model all --prompts 1,7,9 --dataset data/physreason800.jsonl

# Dry run (first 5 items only)
python scripts/run_eval.py --model claude --prompts 7 --dry_run
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from prompts.templates import get_prompt
from models.api_clients import query_model, MODEL_REGISTRY
from metrics import compute_pra, compute_pcs, compute_clvr


def load_dataset(path: str) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_model_prompt(
    model_key: str,
    prompt_level: int,
    items: list[dict],
    output_path: str,
    dry_run: bool = False,
) -> dict:
    """Evaluate one model at one prompt level. Returns aggregate metrics."""

    items_to_eval = items[:5] if dry_run else items
    results = []

    print(f"\n{'─'*60}")
    print(f"  Model: {model_key}  |  Prompt: P{prompt_level}  |  Items: {len(items_to_eval)}")
    print(f"{'─'*60}")

    for item in tqdm(items_to_eval, desc=f"{model_key}/P{prompt_level}"):
        prompt = get_prompt(prompt_level, item["question"])

        try:
            response = query_model(
                model_key=model_key,
                system=prompt["system"],
                user=prompt["user"],
            )
        except Exception as e:
            print(f"\n  ⚠ Error on item {item['id']}: {e}")
            response = ""

        results.append({
            "id":           item["id"],
            "tier":         item["tier"],
            "question":     item["question"],
            "ground_truth": item["ground_truth"],
            "response":     response,
            "prompt_level": prompt_level,
            "model":        model_key,
        })
        time.sleep(0.3)   # gentle rate limiting

    # ── Compute metrics ──────────────────────────────────────────
    preds = [r["response"]     for r in results]
    refs  = [r["ground_truth"] for r in results]

    pra  = compute_pra(preds, refs)
    pcs  = compute_pcs(preds)
    clvr = compute_clvr(preds)

    summary = {
        "model":        model_key,
        "prompt_level": prompt_level,
        "n_items":      len(results),
        "PRA":          round(pra, 4),
        "PCS":          pcs,
        "CLVR":         clvr,
        "raw":          results,
    }

    # ── Save ─────────────────────────────────────────────────────
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"  PRA={pra:.3f}  PCS={pcs:.3f}  CLVR={clvr:.3f}")
    print(f"  Saved → {output_path}")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   type=str,  default="gpt-4o",
                        help="Model key or 'all'")
    parser.add_argument("--prompts", type=str,  default="all",
                        help="Comma-separated levels (e.g. '1,7,9') or 'all'")
    parser.add_argument("--dataset", type=str,  default="data/physreason800.jsonl")
    parser.add_argument("--output",  type=str,  default="results/")
    parser.add_argument("--dry_run", action="store_true",
                        help="Only evaluate first 5 items (no API cost)")
    args = parser.parse_args()

    # Resolve models
    models = (
        list(MODEL_REGISTRY.keys()) if args.model == "all"
        else [args.model]
    )
    # Resolve prompt levels
    if args.prompts == "all":
        levels = list(range(1, 10))
    else:
        levels = [int(x.strip()) for x in args.prompts.split(",")]

    items = load_dataset(args.dataset)
    print(f"Loaded {len(items)} items from {args.dataset}")
    if args.dry_run:
        print("  ⚡ DRY RUN — first 5 items only")

    all_summaries = []
    for model_key in models:
        for level in levels:
            fname = f"{args.output}{model_key}_P{level:02d}.json"
            if Path(fname).exists() and not args.dry_run:
                print(f"  ↩ Skipping {model_key}/P{level} (already exists)")
                continue
            summary = run_model_prompt(
                model_key, level, items, fname, args.dry_run
            )
            all_summaries.append(summary)

    # ── Save combined summary ────────────────────────────────────
    if all_summaries:
        combined_path = f"{args.output}combined_summary.json"
        with open(combined_path, "w") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"\n✅ All results saved to {args.output}")


if __name__ == "__main__":
    main()
