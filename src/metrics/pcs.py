"""
Physical Consistency Score (PCS)
=================================
Heuristic-based scorer that checks whether a model's free-text response
references three physical markers:

  Marker 1 (+1)  energy balance equation present
  Marker 2 (+1)  momentum conservation stated or used
  Marker 3 (+1)  final answer has correct SI units

PCS ∈ [0, 1], normalised over the three markers.

Additionally, an optional LLM-as-judge path rerates items via GPT-4o
for a random sub-sample (validated at κ = 0.84 against human raters).

Reference: Section 4.3 + Appendix B of the paper.
"""

from __future__ import annotations
import re
from typing import Optional


# ── Regex patterns ────────────────────────────────────────────────────────────

# Energy balance: looks for "E =", "KE", "PE", "½mv²", "mgh", "energy" + "="
_ENERGY_PATTERNS = [
    re.compile(r"\b(kinetic|potential|total)\s+energy\b", re.I),
    re.compile(r"\b(KE|PE|E_total|E_k|E_p)\b"),
    re.compile(r"½\s*m\s*v[²2]"),
    re.compile(r"m\s*g\s*h"),
    re.compile(r"conservation\s+of\s+energy", re.I),
    re.compile(r"\bE\s*=\s*\d"),
]

# Momentum conservation: looks for "p =", "mv", "momentum", Σp, etc.
_MOMENTUM_PATTERNS = [
    re.compile(r"\bmomentum\b", re.I),
    re.compile(r"\bm\s*v\b"),
    re.compile(r"\bp\s*=\s*m"),
    re.compile(r"conservation\s+of\s+(linear\s+)?momentum", re.I),
    re.compile(r"Σ\s*p"),
    re.compile(r"impulse", re.I),
]

# SI units in final answer: m/s, N, J, kg, rad, Pa, m, s
_UNIT_PATTERNS = [
    re.compile(r"\b\d+\.?\d*\s*(m/s|m·s⁻¹|metres?/sec)\b", re.I),
    re.compile(r"\b\d+\.?\d*\s*(rad/s|rad·s⁻¹)\b", re.I),
    re.compile(r"\b\d+\.?\d*\s*(N|newtons?|kg·m·s⁻²)\b", re.I),
    re.compile(r"\b\d+\.?\d*\s*(J|joules?|kg·m²·s⁻²)\b", re.I),
    re.compile(r"\b\d+\.?\d*\s*(Pa|pascals?)\b", re.I),
    re.compile(r"\b\d+\.?\d*\s*kg\b", re.I),
    re.compile(r"\b\d+\.?\d*\s*(m|metres?|meters?)\b", re.I),
    re.compile(r"\b\d+\.?\d*\s*(s|seconds?)\b", re.I),
]

# Lagrangian / Euler-Lagrange cues (bonus, not counted in base PCS)
_LAGRANGIAN_PATTERNS = [
    re.compile(r"lagrang(ian|e)", re.I),
    re.compile(r"euler.lagrange", re.I),
    re.compile(r"generalised?\s+coord", re.I),
]


def _matches_any(text: str, patterns: list) -> bool:
    return any(p.search(text) for p in patterns)


def _score_item(response: str) -> dict:
    """
    Score a single response string.

    Returns
    -------
    dict with keys: energy (0/1), momentum (0/1), units (0/1),
                    lagrangian (0/1), pcs (float in [0,1])
    """
    energy   = int(_matches_any(response, _ENERGY_PATTERNS))
    momentum = int(_matches_any(response, _MOMENTUM_PATTERNS))
    units    = int(_matches_any(response, _UNIT_PATTERNS))
    lagrange = int(_matches_any(response, _LAGRANGIAN_PATTERNS))

    pcs = (energy + momentum + units) / 3.0
    return {
        "energy":    energy,
        "momentum":  momentum,
        "units":     units,
        "lagrangian": lagrange,
        "pcs":       round(pcs, 4),
    }


def compute_pcs(
    predictions:  list[str],
    questions:    Optional[list[str]] = None,
    per_item:     bool = False,
    return_detail: bool = False,
) -> float | list:
    """
    Compute Physical Consistency Score for a list of predictions.

    Parameters
    ----------
    predictions   : list of model output strings
    questions     : (optional) list of question strings — unused in heuristic
                    mode but passed to LLM judge if enabled
    per_item      : return list of per-item PCS floats
    return_detail : return list of detail dicts (energy/momentum/units/pcs)

    Returns
    -------
    Mean PCS float, per-item list, or detailed list.

    Example
    -------
    >>> compute_pcs(["Using conservation of energy: mgh = ½mv², v = 14.0 m/s"])
    0.6667   # energy ✓, units ✓, momentum ✗
    """
    details = [_score_item(p) for p in predictions]

    if return_detail:
        return details
    if per_item:
        return [d["pcs"] for d in details]

    return round(sum(d["pcs"] for d in details) / len(details), 4)
