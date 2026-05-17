<div align="center">

# Do Physical Laws Help LLMs Think?
## Graded Prompt Engineering for Physical Reasoning in Large Language Models

<p align="center">
  <a href="https://github.com/nouniiefhizuf/pild-evaluation/blob/main/docs/METRICS.md">
    <img src="https://img.shields.io/badge/Docs-METRICS.md-blue?logo=readthedocs" alt="Docs">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.9%2B-blue.svg" alt="Python 3.9+">
  </a>
  <a href="https://huggingface.co/datasets/allenai/sciq">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97-PhysReason--800-yellow" alt="HuggingFace">
  </a>
  <img src="https://img.shields.io/badge/models-5%20LLMs-green" alt="5 LLMs">
  <img src="https://img.shields.io/badge/prompts-P1--P9-orange" alt="P1-P9">
</p>

<p align="center">
  <b>Ahmed Soltani · Ryan Chanchah · Skander Darghouth · Khalil Ben Rejeb</b><br>
  <i>South Mediterranean University (MedTech), Tunis, Tunisia</i><br>
  CS321 & Prompt Engineering — Supervisor: Prof. Abdeldjalil Labed
</p>

<p align="center">
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-prompts-p1p9">Prompts</a> •
  <a href="#-reproducing-results">Reproduce</a> •
  <a href="#-results">Results</a> •
  <a href="#-citation">Citation</a>
</p>

---

</div>

> **TL;DR** We systematically study how physics-informed prompting affects LLM physical reasoning across **5 models** and **9 graded prompt levels (P1–P9)**. Full physics chain-of-thought (P9) yields up to **+31.4 pp accuracy** over zero-shot (P1), with open-weight models benefiting *more* than closed models. A two-way ANOVA shows prompt level explains **47.1% of within-item variance** — more than the choice of model itself.

---

## 📋 Overview

```
pild-evaluation/
├── src/
│   ├── metrics/          # PRA, BERTScore, PCS, CLVR implementations
│   ├── prompts/          # P1–P9 template definitions
│   └── models/           # API clients (OpenAI, Anthropic, Google, Together)
├── scripts/
│   ├── build_physreason800.py   # Assembles the benchmark from sources
│   ├── run_eval.py              # Main evaluation loop
│   └── run_stats.py             # Statistical tests (Wilcoxon, ANOVA)
├── data/
│   └── simvignettes_200.jsonl   # Custom Tier-4 rigid-body vignettes
├── results/                     # Raw outputs and aggregated tables
├── configs/
│   └── config.yaml              # All hyperparameters and model settings
└── docs/
    └── METRICS.md               # Formal metric definitions
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/nouniiefhizuf/pild-evaluation.git
cd pild-evaluation
pip install -e .
```

### 2. Set API keys

```bash
cp configs/.env.example configs/.env
# Then fill in your keys:
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...
# GOOGLE_API_KEY=...
# TOGETHER_API_KEY=...
```

### 3. Build PhysReason-800

```bash
python scripts/build_physreason800.py --seed 42 --output data/physreason800.jsonl
```

### 4. Run evaluation (single model, all prompts)

```bash
python scripts/run_eval.py \
    --model gpt-4o \
    --prompts all \
    --dataset data/physreason800.jsonl \
    --output results/gpt4o_all_prompts.json
```

### 5. Run statistical analysis

```bash
python scripts/run_stats.py \
    --results_dir results/ \
    --output results/statistical_summary.json
```

### 6. Reproduce all paper results

```bash
bash scripts/reproduce_all.sh   # ⚠️ requires all 5 API keys; ~4.7M tokens total
```

---

## 📊 Dataset

### PhysReason-800

Our benchmark combines three sources into 800 balanced items across four difficulty tiers:

| Tier | Description | n | Source | Conservation laws |
|------|-------------|---|--------|-------------------|
| T1 | Recall / definition | 200 | SciQ | 0% |
| T2 | Single-step mechanics | 200 | SciQ + SciEval | 42% |
| T3 | Multi-step reasoning | 200 | SciEval + SimVig. | 81% |
| T4 | Multi-body / fluid | 200 | SimVignettes | 100% |

**Download source datasets:**

```python
from datasets import load_dataset

# SciQ  (Welbl et al., 2017)
sciq    = load_dataset("allenai/sciq")          # 13,679 questions, 2.82 MB

# SciEval / physics subset  (Sun et al., 2023)
scieval = load_dataset("OpenDFM/SciEval")        # ~18,000 questions

# SimVignettes — bundled in this repo
# data/simvignettes_200.jsonl  (CC BY 4.0)
```

**Or build PhysReason-800 directly:**

```bash
python scripts/build_physreason800.py --seed 42
# → data/physreason800_train.jsonl  (640 items)
# → data/physreason800_test.jsonl   (160 items)
```

**Data format:**

```json
{
  "id": "t4_sv_042",
  "tier": 4,
  "source": "simvignette",
  "question": "Two uniform rods, each mass 2 kg and length 0.8 m, are pinned at one end and released from horizontal. Rod B is attached to the tip of Rod A. Find the angular velocity of Rod A when vertical.",
  "ground_truth": "3.83 rad/s",
  "solution": "Using Lagrangian mechanics: T = 0.5*I_A*dθ_A² + ...; energy conservation gives ω_A = 3.83 rad/s",
  "conservation_laws": ["energy"],
  "difficulty": "hard"
}
```

---

## 🗣️ Prompts P1–P9

Our nine-level taxonomy adds exactly one physics-grounding element per level:

| Level | Name | Key addition | Extra tokens |
|-------|------|-------------|-------------|
| P1 | Zero-shot bare | — | 0 |
| P2 | Zero-shot instructed | "Answer the following physics question:" | +8 |
| P3 | Role priming | System: "You are an expert physicist." | +11 |
| P4 | Role + step | "Think step by step." | +17 |
| P5 | Conservation law citation | Relevant law stated before question | +48 |
| P6 | Dimensional analysis | "Identify quantities and units first." | +71 |
| P7 | Physics CoT | 3-step scaffold (Laws → Equations → Solve) | +139 |
| P8 | Lagrangian cue | Euler–Lagrange formulation hint | +224 |
| P9 | Full Physics-Informed CoT | P7 + P8 + role + 1-shot analogy | +312 |

**Use prompts in code:**

```python
from src.prompts.templates import get_prompt

question = "A 5 kg ball falls from rest at 10 m. What is its speed at impact?"

# Get any level
p7_prompt = get_prompt(level=7, question=question)
p9_prompt = get_prompt(level=9, question=question)

print(p9_prompt["system"])   # system turn
print(p9_prompt["user"])     # user turn
```

Full verbatim prompt text for all nine levels: [`docs/PROMPTS.md`](docs/PROMPTS.md)

---

## 📐 Metrics

We implement four complementary metrics. See [`docs/METRICS.md`](docs/METRICS.md) for formal definitions.

| Metric | Description | Better |
|--------|-------------|--------|
| **PRA** | Physical Reasoning Accuracy (exact / ±5%) | ↑ |
| **BERTScore** | Semantic similarity of explanations (roberta-large) | ↑ |
| **PCS** | Physical Consistency Score — checks energy balance, momentum, units | ↑ |
| **CLVR** | Conservation Law Violation Rate | ↓ |

```python
from src.metrics import compute_all_metrics

scores = compute_all_metrics(
    predictions=["The speed is 14.0 m/s using energy conservation: v = sqrt(2gh)"],
    references=["14.0 m/s"],
    questions=["A 5 kg ball falls 10 m from rest. Speed at impact?"]
)
# → {"PRA": 1.0, "BERTScore": 0.91, "PCS": 0.83, "CLVR": 0.0}
```

---

## 📈 Results

### Main Results — PRA (%) across models and prompt levels

| Model | P1 | P4 | P7 | **P9** | Δ (P1→P9) | Tier-4 P9 |
|-------|----|----|----|----|-----------|-----------|
| GPT-4o | 64.2 [60.9, 67.5] | 71.3 | 81.5 | **87.1** [84.8, 89.4] | +22.9 | 82.4 |
| Claude 3.5 | 62.7 [59.3, 66.1] | 70.5 | 80.3 | **86.3** [83.9, 88.7] | +23.6 | 81.0 |
| Gemini 1.5 | 60.3 [56.9, 63.7] | 68.7 | 78.8 | **84.4** [81.9, 86.9] | +24.1 | 78.7 |
| Llama-3-70B | 51.4 [47.9, 54.9] | 63.1 | 77.1 | **82.5** [79.9, 85.1] | +31.1 | 76.2 |
| Mixtral-8x22B | 49.1 [45.6, 52.6] | 61.4 | 75.9 | **80.5** [77.8, 83.2] | +31.4 | 73.9 |

*95% CI in brackets. All P1 vs. P9 differences: p < 0.001 (Wilcoxon, Holm–Bonferroni corrected).*

### ANOVA Summary

| Source | df | F | η²_p | p |
|--------|-----|-----|------|---|
| Prompt level (A) | 8, 6392 | 712.4 | .471 | < .001 |
| Model (B) | 4, 3196 | 89.3 | .101 | < .001 |
| A × B interaction | 32, 25568 | 28.7 | .034 | < .001 |

**Key finding:** Prompt level explains 4.7× more variance than model choice.

### Additional Metrics (averaged across all models, P1 → P9)

| Metric | P1 | P9 | Δ | p |
|--------|----|----|---|---|
| PRA (%) ↑ | 57.5 | 84.2 | +26.7 | < .001 |
| BERTScore F1 ↑ | 0.791 | 0.863 | +0.072 | < .001 |
| PCS ↑ | 0.311 | 0.748 | +0.437 | < .001 |
| CLVR (%) ↓ | 47.3 | 19.8 | −27.5 | < .001 |

---

## 🔁 Reproducing Results

All experiments use `temperature=0.0` and `seed=42` throughout.

```bash
# Step 1 — build dataset
python scripts/build_physreason800.py --seed 42

# Step 2 — run all models × all prompts
#   (~4.7M tokens; estimated cost: ~$35 USD at May 2025 pricing)
for MODEL in gpt-4o claude-3-5-sonnet-20241022 gemini-1.5-pro-002 \
             Meta-Llama-3-70B-Instruct Mixtral-8x22B-Instruct-v0.1; do
  python scripts/run_eval.py \
      --model $MODEL \
      --prompts all \
      --dataset data/physreason800.jsonl \
      --output results/${MODEL}_results.json
done

# Step 3 — aggregate and run statistics
python scripts/run_stats.py --results_dir results/ --output results/summary.json

# Step 4 — generate tables (LaTeX)
python scripts/make_tables.py --summary results/summary.json --output results/tables/
```

Alternatively, use cached outputs (no API keys needed):

```bash
# Download pre-computed model outputs (~48 MB)
python scripts/download_cached_results.py
python scripts/run_stats.py --results_dir results/cached/ --output results/summary.json
```

---

## 🛠 Installation

### Requirements

```
Python >= 3.9
openai >= 1.30.0
anthropic >= 0.28.0
google-generativeai >= 0.7.0
together >= 1.2.0
datasets >= 2.19.0
bert-score >= 0.3.13
scipy >= 1.13.0
statsmodels >= 0.14.0
pandas >= 2.2.0
matplotlib >= 3.8.0
seaborn >= 0.13.0
tqdm >= 4.66.0
pyyaml >= 6.0.0
```

### Full install

```bash
# Option A — editable install (recommended for development)
pip install -e ".[dev]"

# Option B — minimal install (evaluation only)
pip install -r requirements.txt
```

---

## ⚙️ Configuration

All settings live in [`configs/config.yaml`](configs/config.yaml):

```yaml
models:
  gpt4o:
    name: gpt-4o-2024-11-20
    temperature: 0.0
    max_tokens: 1024

evaluation:
  dataset: data/physreason800.jsonl
  seed: 42
  metrics: [PRA, BERTScore, PCS, CLVR]
  judge_model: gpt-4o-2024-11-20   # for PCS LLM-as-judge

prompts:
  levels: [1, 2, 3, 4, 5, 6, 7, 8, 9]
```

---

## 📝 Citation

If you use PhysReason-800, the P1–P9 taxonomy, or the PCS metric in your work, please cite:

```bibtex
@article{soltani2025physicalprompts,
  title     = {Do Physical Laws Help {LLM}s Think? Graded Prompt Engineering
               for Physical Reasoning in Large Language Models},
  author    = {Soltani, Ahmed and Chanchah, Ryan and Darghouth, Skander
               and {Ben Rejeb}, Khalil},
  journal   = {CS321 \& Prompt Engineering, South Mediterranean University},
  year      = {2025},
  url       = {https://github.com/nouniiefhizuf/pild-evaluation}
}
```

---

## 📄 License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

The SimVignettes dataset (`data/simvignettes_200.jsonl`) is released under **CC BY 4.0**.  
SciQ is CC BY-NC 3.0; SciEval is MIT. See [`data/LICENSES.md`](data/LICENSES.md).

---

## 🤝 Acknowledgements

We thank Prof. Abdeldjalil Labed for supervision and guidance, and the 14 expert
validators who completed our questionnaire. We also thank the maintainers of
[AllenAI SciQ](https://allenai.org/data/sciq),
[OpenDFM SciEval](https://github.com/OpenDFM/SciEval), and
[PyBullet](https://pybullet.org) for making their resources publicly available.

---

<div align="center">
<sub>South Mediterranean University (MedTech) · Tunis, Tunisia · 2025</sub>
</div>
