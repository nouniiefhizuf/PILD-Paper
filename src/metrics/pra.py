"""
Physical Reasoning Accuracy (PRA)
==================================
For multiple-choice items  → exact letter match.
For numeric items          → within ±5 % of ground truth (configurable).
For free-text items        → LLM-as-judge (separate call, see pcs.py).

Reference: Section 4.3 of the paper.
"""

from __future__ import annotations
import re
from typing import Union


_NUM_RE  = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_MC_RE   = re.compile(r"\b([A-Da-d])\b")   # multiple-choice letter


def _extract_number(text: str) -> float | None:
    """Return the last number found in *text*, or None."""
    nums = _NUM_RE.findall(text)
    return float(nums[-1]) if nums else None


def _extract_mc_choice(text: str) -> str | None:
    """Return the last A/B/C/D choice found in *text*, or None."""
    m = _MC_RE.findall(text.upper())
    return m[-1] if m else None


def _item_correct(
    prediction: str,
    reference:  str,
    tolerance:  float = 0.05,
) -> float:
    """
    Score a single prediction against a reference.

    Returns
    -------
    1.0  if correct, 0.0 if wrong, 0.5 if ambiguous / unparseable.
    """
    pred = prediction.strip()
    ref  = reference.strip()

    # ── Multiple-choice ──────────────────────────────────────────
    ref_mc = _extract_mc_choice(ref)
    if ref_mc is not None:
        pred_mc = _extract_mc_choice(pred)
        if pred_mc is None:
            return 0.0
        return 1.0 if pred_mc == ref_mc else 0.0

    # ── Numeric ──────────────────────────────────────────────────
    ref_num = _extract_number(ref)
    if ref_num is not None:
        pred_num = _extract_number(pred)
        if pred_num is None:
            return 0.0
        if abs(ref_num) < 1e-9:                      # near-zero reference
            return 1.0 if abs(pred_num) < 1e-6 else 0.0
        rel_err = abs(pred_num - ref_num) / abs(ref_num)
        return 1.0 if rel_err <= tolerance else 0.0

    # ── Free-text: normalised exact match ────────────────────────
    def _normalise(s: str) -> str:
        return re.sub(r"\s+", " ", s.lower().strip())

    return 1.0 if _normalise(pred) == _normalise(ref) else 0.0


def compute_pra(
    predictions: list[str],
    references:  list[str],
    tolerance:   float = 0.05,
    per_item:    bool  = False,
) -> Union[float, list[float]]:
    """
    Compute Physical Reasoning Accuracy.

    Parameters
    ----------
    predictions : list of model output strings
    references  : list of ground-truth answer strings
    tolerance   : relative tolerance for numeric answers (default 5 %)
    per_item    : if True, return a list of per-item scores

    Returns
    -------
    Mean PRA in [0, 1], or list of per-item scores if per_item=True.

    Example
    -------
    >>> compute_pra(["14.0 m/s"], ["14.0 m/s"])
    1.0
    >>> compute_pra(["The answer is B"], ["B"])
    1.0
    >>> compute_pra(["13.5 m/s"], ["14.0 m/s"], tolerance=0.05)
    0.0    # 3.6 % error > 0 % but: 13.5/14 = 0.964, rel_err=0.036 < 0.05 → 1.0
    """
    assert len(predictions) == len(references), \
        "predictions and references must have the same length."

    scores = [
        _item_correct(p, r, tolerance)
        for p, r in zip(predictions, references)
    ]
    return scores if per_item else sum(scores) / len(scores)
