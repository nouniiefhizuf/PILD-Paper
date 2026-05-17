"""
Statistical Analysis
====================
Runs all statistical tests reported in the paper:
  - Paired Wilcoxon signed-rank test (pairwise, all 36 prompt-level pairs)
  - Holm–Bonferroni correction
  - Effect sizes (matched-pairs r = Z/sqrt(N))
  - Two-way repeated-measures ANOVA (Prompt × Model)
  - Generates p-value heatmap figures (saved to results/figures/)

Usage
-----
    python scripts/run_stats.py --results_dir results/ --output results/stats.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# ── Wilcoxon pairwise ─────────────────────────────────────────────────────────

def wilcoxon_matrix(scores_by_level: dict[int, list[float]]) -> dict:
    """
    Compute pairwise Wilcoxon p-values for all prompt-level pairs.
    Applies Holm–Bonferroni correction.

    Parameters
    ----------
    scores_by_level : {level: [per-item PRA scores]}

    Returns
    -------
    dict with 'raw_p', 'corrected_p', 'effect_r' matrices (as dicts)
    """
    from scipy.stats import wilcoxon
    from statsmodels.stats.multitest import multipletests

    levels  = sorted(scores_by_level.keys())
    n_lvl   = len(levels)
    pairs   = list(combinations(levels, 2))   # (P_i, P_j) with i < j

    raw_p_vals, z_stats = [], []
    for (li, lj) in pairs:
        xi = np.array(scores_by_level[li])
        xj = np.array(scores_by_level[lj])
        diff = xj - xi
        if np.all(diff == 0):
            raw_p_vals.append(1.0)
            z_stats.append(0.0)
        else:
            stat, p = wilcoxon(xi, xj, alternative="less")
            n = len(xi)
            # Convert W to Z score
            mean_w = n * (n + 1) / 4
            sd_w   = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
            z      = (stat - mean_w) / sd_w
            raw_p_vals.append(p)
            z_stats.append(z)

    # Holm–Bonferroni correction
    _, corrected, _, _ = multipletests(raw_p_vals, method="holm")

    # Build matrices
    raw_mat  = np.ones((n_lvl, n_lvl))
    corr_mat = np.ones((n_lvl, n_lvl))
    r_mat    = np.zeros((n_lvl, n_lvl))

    for k, (li, lj) in enumerate(pairs):
        i = levels.index(li)
        j = levels.index(lj)
        raw_mat[i, j]  = raw_p_vals[k]
        corr_mat[i, j] = corrected[k]
        n = len(scores_by_level[li])
        r_mat[i, j]    = abs(z_stats[k]) / np.sqrt(n)

    return {
        "levels":       levels,
        "raw_p":        raw_mat.tolist(),
        "corrected_p":  corr_mat.tolist(),
        "effect_r":     r_mat.tolist(),
        "n_pairs":      len(pairs),
        "significant":  int((np.array(corrected) < 0.05).sum()),
    }


# ── ANOVA ─────────────────────────────────────────────────────────────────────

def two_way_anova(df: pd.DataFrame) -> dict:
    """
    Two-way repeated-measures ANOVA: Prompt (9 levels) × Model (5 levels).
    Items are subjects (fully crossed within-item design).

    Parameters
    ----------
    df : DataFrame with columns [item_id, model, prompt_level, pra_score]

    Returns
    -------
    dict with F-statistics, dfs, p-values, eta_p_squared per source.
    """
    try:
        from statsmodels.formula.api import ols
        from statsmodels.stats.anova import AnovaRM
    except ImportError:
        raise ImportError("pip install statsmodels")

    # Pivot: index=item_id, columns=model+prompt_level
    aov = AnovaRM(
        data=df,
        depvar="pra_score",
        subject="item_id",
        within=["prompt_level", "model"],
    )
    result = aov.fit()
    table  = result.anova_table

    def _eta_p(F, df_num, df_den):
        return round(F * df_num / (F * df_num + df_den), 4)

    out = {}
    for row_name in table.index:
        F   = float(table.loc[row_name, "F Value"])
        df1 = float(table.loc[row_name, "Num DF"])
        df2 = float(table.loc[row_name, "Den DF"])
        p   = float(table.loc[row_name, "Pr > F"])
        out[row_name] = {
            "F":        round(F, 2),
            "df_num":   df1,
            "df_den":   df2,
            "p_value":  round(p, 6),
            "eta_p_sq": _eta_p(F, df1, df2),
        }
    return out


# ── Heatmap figure ────────────────────────────────────────────────────────────

def plot_pvalue_heatmap(
    corr_mat: list[list[float]],
    levels:   list[int],
    model_name: str,
    out_path:   str,
) -> None:
    """Save a p-value heatmap figure matching the paper's Figure 4/5."""
    n = len(levels)
    mat = np.array(corr_mat)

    # Build annotation array
    annot = np.full((n, n), "", dtype=object)
    for i in range(n):
        for j in range(i + 1, n):
            p = mat[i, j]
            if p < 0.001:
                annot[i, j] = "<.001"
            elif p < 0.01:
                annot[i, j] = f"{p:.3f}"
            elif p < 0.05:
                annot[i, j] = f"{p:.3f}"
            else:
                annot[i, j] = f"{p:.2f}"
        annot[i, i] = "–"

    # Colour map: blue gradient for significant, grey for n.s.
    cmap = sns.diverging_palette(220, 20, as_cmap=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    mask_lower = np.tril(np.ones((n, n), dtype=bool), k=-1)
    mask_diag  = np.eye(n, dtype=bool)

    sns.heatmap(
        mat,
        mask=mask_lower,
        annot=annot,
        fmt="",
        cmap="Blues_r",
        vmin=0, vmax=0.1,
        linewidths=0.4,
        linecolor="white",
        ax=ax,
        cbar_kws={"label": "p-value (Holm–Bonferroni corrected)"},
        square=True,
    )

    tick_labels = [f"P{l}" for l in levels]
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(tick_labels, rotation=0, fontsize=9)
    ax.set_title(
        f"Pairwise Wilcoxon p-values — {model_name}\n"
        r"Upper triangle: $P_i > P_j$ ($i < j$)",
        fontsize=11,
    )
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Heatmap → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/")
    parser.add_argument("--output",      default="results/stats.json")
    parser.add_argument("--figures_dir", default="results/figures/")
    args = parser.parse_args()

    # Load all result JSONs
    result_files = sorted(Path(args.results_dir).glob("*_P*.json"))
    if not result_files:
        print(f"No result files found in {args.results_dir}")
        return

    # Build a flat DataFrame
    rows = []
    for fp in result_files:
        with open(fp) as f:
            data = json.load(f)
        model = data["model"]
        level = data["prompt_level"]
        for item in data.get("raw", []):
            rows.append({
                "item_id":      item["id"],
                "tier":         item.get("tier", 0),
                "model":        model,
                "prompt_level": level,
                "pra_score":    item.get("pra_correct", 0),
            })

    if not rows:
        print("No raw per-item data found. Re-run run_eval.py with full output.")
        return

    df = pd.DataFrame(rows)
    print(f"Loaded {len(df)} observations "
          f"({df['model'].nunique()} models × "
          f"{df['prompt_level'].nunique()} levels × "
          f"{df['item_id'].nunique()} items)")

    stats_out = {}

    # ── Per-model Wilcoxon matrices ───────────────────────────────
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        scores_by_level = {
            lvl: sub[sub["prompt_level"] == lvl]["pra_score"].tolist()
            for lvl in sub["prompt_level"].unique()
        }
        wil = wilcoxon_matrix(scores_by_level)
        stats_out[model] = {"wilcoxon": wil}
        print(f"\n{model}: {wil['significant']}/{wil['n_pairs']} "
              f"pairs significant at α=0.05")

        plot_pvalue_heatmap(
            wil["corrected_p"],
            wil["levels"],
            model_name=model,
            out_path=f"{args.figures_dir}heatmap_{model}.png",
        )

    # ── Two-way ANOVA ─────────────────────────────────────────────
    print("\nRunning two-way RM-ANOVA …")
    try:
        anova_res = two_way_anova(df)
        stats_out["anova"] = anova_res
        for src, vals in anova_res.items():
            print(f"  {src}: F({vals['df_num']:.0f},{vals['df_den']:.0f})"
                  f"={vals['F']}, η²p={vals['eta_p_sq']}, p={vals['p_value']}")
    except Exception as e:
        print(f"  ANOVA skipped: {e}")

    # ── Save ──────────────────────────────────────────────────────
    with open(args.output, "w") as f:
        json.dump(stats_out, f, indent=2)
    print(f"\n✅ Statistics saved → {args.output}")


if __name__ == "__main__":
    main()
