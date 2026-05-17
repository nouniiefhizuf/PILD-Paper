#!/usr/bin/env bash
# ============================================================
# reproduce_all.sh
# One-command script to reproduce all results in the paper.
#
# Requirements:
#   - All API keys set in configs/.env
#   - pip install -e . already run
#
# Estimated cost: ~$35 USD (4.7M tokens across 5 models × 9 prompts × 800 items)
# Estimated time: 8–12 hours (rate-limited API calls)
# ============================================================

set -e   # exit on any error

echo "=================================================="
echo " PILD Evaluation — Full Reproduction Script"
echo "=================================================="
echo ""

# ── Check API keys ──────────────────────────────────────
echo "[0/5] Checking API keys ..."
source configs/.env 2>/dev/null || { echo "ERROR: configs/.env not found. Copy configs/.env.example and fill in keys."; exit 1; }
for KEY in OPENAI_API_KEY ANTHROPIC_API_KEY GOOGLE_API_KEY TOGETHER_API_KEY; do
  [ -n "${!KEY}" ] || { echo "ERROR: $KEY is not set."; exit 1; }
done
echo "  ✓ All API keys found"

# ── Step 1: Build dataset ───────────────────────────────
echo ""
echo "[1/5] Building PhysReason-800 (seed=42) ..."
python scripts/build_physreason800.py \
  --seed 42 \
  --output data/physreason800.jsonl \
  --simvig_path data/simvignettes_200.jsonl

# ── Step 2: Run evaluation ──────────────────────────────
echo ""
echo "[2/5] Running evaluation (all models × all prompt levels) ..."
echo "  This step calls the APIs ~45 times (5 models × 9 levels)."
echo ""

for MODEL in gpt-4o claude gemini llama3 mixtral; do
  echo "  ── Model: $MODEL ──"
  python scripts/run_eval.py \
    --model "$MODEL" \
    --prompts all \
    --dataset data/physreason800.jsonl \
    --output results/
done

# ── Step 3: Statistical analysis ────────────────────────
echo ""
echo "[3/5] Running statistical analysis ..."
python scripts/run_stats.py \
  --results_dir results/ \
  --output results/stats.json \
  --figures_dir results/figures/

# ── Step 4: Generate tables ─────────────────────────────
echo ""
echo "[4/5] Generating LaTeX tables ..."
python scripts/make_tables.py \
  --results_dir results/ \
  --output results/tables/

# ── Step 5: Validate against paper numbers ──────────────
echo ""
echo "[5/5] Validating results against paper ..."
python scripts/validate_results.py \
  --results results/combined_summary.json \
  --tolerance 0.02   # allow ±2pp from paper numbers

echo ""
echo "=================================================="
echo " ✅ All results reproduced. Check results/ folder."
echo "=================================================="
