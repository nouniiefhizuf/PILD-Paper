"""
Build PhysReason-800
====================
Assembles the 800-item benchmark from three sources:
  S1  SciQ         → Tier-1 (recall) + Tier-2 (single-step)
  S2  SciEval      → Tier-2 + Tier-3 (multi-step)
  S3  SimVignettes → Tier-3 + Tier-4 (multi-body / fluid)

Usage
-----
    python scripts/build_physreason800.py --seed 42 --output data/physreason800.jsonl

Output
------
  data/physreason800.jsonl       (800 items, all tiers)
  data/physreason800_train.jsonl (640 items, 80 %)
  data/physreason800_test.jsonl  (160 items, 20 %)
"""

import argparse
import json
import random
import os
from pathlib import Path


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_sciq(n_tier1: int = 200, n_tier2: int = 100, seed: int = 42):
    """Load SciQ via HuggingFace datasets and tag items by tier."""
    try:
        from datasets import load_dataset
        ds = load_dataset("allenai/sciq", split="train+validation+test")
    except Exception as e:
        raise RuntimeError(f"Could not load SciQ: {e}\n"
                           "Run: pip install datasets")

    # Filter to physics-relevant questions
    PHYSICS_KEYWORDS = [
        "force", "velocity", "acceleration", "mass", "energy", "momentum",
        "gravity", "friction", "pressure", "fluid", "wave", "electric",
        "magnetic", "newton", "joule", "watt", "power", "work", "potential",
    ]
    physics_items = [
        x for x in ds
        if any(kw in x["question"].lower() for kw in PHYSICS_KEYWORDS)
    ]

    rng = random.Random(seed)
    rng.shuffle(physics_items)

    tier1_items, tier2_items = [], []
    for item in physics_items:
        q_len = len(item["question"].split())
        # Recall questions tend to be short; single-step have worked examples
        if q_len < 15 and len(tier1_items) < n_tier1:
            tier1_items.append({
                "id":     f"t1_sciq_{len(tier1_items):04d}",
                "tier":   1,
                "source": "sciq",
                "question": item["question"],
                "ground_truth": item["correct_answer"],
                "distractors": [
                    item["distractor1"],
                    item["distractor2"],
                    item["distractor3"],
                ],
                "support":  item.get("support", ""),
                "conservation_laws": [],
                "difficulty": "easy",
            })
        elif q_len >= 15 and len(tier2_items) < n_tier2:
            tier2_items.append({
                "id":     f"t2_sciq_{len(tier2_items):04d}",
                "tier":   2,
                "source": "sciq",
                "question": item["question"],
                "ground_truth": item["correct_answer"],
                "conservation_laws": [],
                "difficulty": "medium",
            })

    return tier1_items, tier2_items


def load_scieval(n_tier2: int = 100, n_tier3: int = 200, seed: int = 42):
    """Load SciEval physics subset."""
    try:
        from datasets import load_dataset
        ds = load_dataset("OpenDFM/SciEval", split="test")
    except Exception as e:
        raise RuntimeError(f"Could not load SciEval: {e}\n"
                           "Run: pip install datasets")

    physics = [
        x for x in ds
        if (x.get("subject") or "").lower() in ("physics", "physical science")
        or (x.get("category") or "").lower() == "physics"
    ]
    rng = random.Random(seed + 1)
    rng.shuffle(physics)

    tier2_items, tier3_items = [], []
    for i, item in enumerate(physics):
        q = item.get("question", "") or item.get("input", "")
        ans = item.get("answer", "") or item.get("output", "")
        n_steps = q.count("?") + q.count("Find") + q.count("Calculate")
        if n_steps <= 1 and len(tier2_items) < n_tier2:
            tier2_items.append({
                "id":     f"t2_scieval_{len(tier2_items):04d}",
                "tier":   2,
                "source": "scieval",
                "question": q,
                "ground_truth": ans,
                "conservation_laws": ["energy"] if "energy" in q.lower() else [],
                "difficulty": "medium",
            })
        elif n_steps > 1 and len(tier3_items) < n_tier3:
            tier3_items.append({
                "id":     f"t3_scieval_{len(tier3_items):04d}",
                "tier":   3,
                "source": "scieval",
                "question": q,
                "ground_truth": ans,
                "conservation_laws": ["energy", "momentum"],
                "difficulty": "hard",
            })

    return tier2_items, tier3_items


def load_simvignettes(path: str = "data/simvignettes_200.jsonl"):
    """Load the custom SimVignettes dataset."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"SimVignettes not found at {path}.\n"
            f"Make sure you cloned the full repository."
        )
    items = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def split_dataset(items: list, train_ratio: float = 0.8, seed: int = 42):
    """Stratified split by tier."""
    by_tier: dict[int, list] = {}
    for item in items:
        by_tier.setdefault(item["tier"], []).append(item)

    train, test = [], []
    rng = random.Random(seed)
    for tier_items in by_tier.values():
        rng.shuffle(tier_items)
        n_train = int(len(tier_items) * train_ratio)
        train.extend(tier_items[:n_train])
        test.extend(tier_items[n_train:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def save_jsonl(items: list, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  ✓ Saved {len(items)} items → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build PhysReason-800")
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--output",      type=str,   default="data/physreason800.jsonl")
    parser.add_argument("--simvig_path", type=str,   default="data/simvignettes_200.jsonl")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    args = parser.parse_args()

    print("Building PhysReason-800 …")
    print(f"  Random seed: {args.seed}")

    print("\n[1/3] Loading SciQ …")
    t1_sciq, t2_sciq = load_sciq(
        n_tier1=200, n_tier2=100, seed=args.seed
    )

    print("[2/3] Loading SciEval …")
    t2_scieval, t3_scieval = load_scieval(
        n_tier2=100, n_tier3=200, seed=args.seed
    )

    print("[3/3] Loading SimVignettes …")
    simvig = load_simvignettes(args.simvig_path)
    # Use first 200 as Tier-4
    t4_items = [
        {**x, "tier": 4, "difficulty": "very_hard"}
        for x in simvig[:200]
    ]

    # Combine Tier-2 (SciQ + SciEval = 200 total)
    tier2_all = t2_sciq + t2_scieval   # 100 + 100

    # Combine Tier-3 (SciEval only here; add SimVig Tier-3 if available)
    tier3_all = t3_scieval[:200]

    all_items = t1_sciq + tier2_all + tier3_all + t4_items
    assert len(all_items) == 800, f"Expected 800 items, got {len(all_items)}"

    # Save combined
    save_jsonl(all_items, args.output)

    # Save train/test splits
    train, test = split_dataset(all_items, args.train_ratio, args.seed)
    base = args.output.replace(".jsonl", "")
    save_jsonl(train, f"{base}_train.jsonl")
    save_jsonl(test,  f"{base}_test.jsonl")

    print(f"\n✅ PhysReason-800 ready:")
    print(f"   Tier-1 (recall):       {len(t1_sciq):>4} items")
    print(f"   Tier-2 (single-step):  {len(tier2_all):>4} items")
    print(f"   Tier-3 (multi-step):   {len(tier3_all):>4} items")
    print(f"   Tier-4 (multi-body):   {len(t4_items):>4} items")
    print(f"   Train split:           {len(train):>4} items")
    print(f"   Test split:            {len(test):>4} items")


if __name__ == "__main__":
    main()
