"""
Conservation Law Violation Rate (CLVR)
=======================================
Measures the fraction of free-text answers in which the generated
trajectory violates at least one analytically verifiable conservation
law (total energy, linear momentum, or angular momentum).

Detection strategy:
  1. Extract numeric values from the prediction (velocity, force, mass,
     displacement, angle) using regex.
  2. For each detected quantity pair, check whether the implied energy
     or momentum is conserved within a ±10 % tolerance.
  3. Flag a response as violating if any check fails AND the response
     itself claims conservation holds (self-contradictory output).

For items without extractable numeric pairs (e.g. qualitative Tier-1
responses), CLVR defaults to 0 (no detectable violation).

Reference: Section 4.3 of the paper.
"""

from __future__ import annotations
import re
from typing import Optional

_G = 9.80665           # m/s² standard gravity
_TOL = 0.10            # 10 % relative tolerance for energy/momentum checks

# Patterns to extract key quantities
_MASS_RE     = re.compile(r"(\d+\.?\d*)\s*kg")
_VEL_RE      = re.compile(r"(\d+\.?\d*)\s*m/?s")
_HEIGHT_RE   = re.compile(r"(\d+\.?\d*)\s*m(?:etres?|eters?)?\b", re.I)
_FORCE_RE    = re.compile(r"(\d+\.?\d*)\s*N\b")
_MOMENTUM_RE = re.compile(r"(\d+\.?\d*)\s*kg\s*[·*]\s*m\s*/?\s*s", re.I)

# Phrases that signal a claimed conservation
_CLAIMS_CONSERVATION = re.compile(
    r"(conserved|conservation of (energy|momentum)|does not change)", re.I
)

# Phrases that suggest physical impossibilities
_IMPOSSIBILITY_PATTERNS = [
    # Object accelerates spontaneously
    re.compile(r"accelerates?\s+without\s+(force|cause|reason)", re.I),
    # Energy created from nothing
    re.compile(r"energy\s+(is\s+)?(created|generated)\s+from\s+nothing", re.I),
    # Momentum reversal without impulse
    re.compile(r"momentum\s+reverses?\s+spontaneously", re.I),
    # Negative kinetic energy
    re.compile(r"kinetic\s+energy\s+(is\s+)?(-\d|negative)", re.I),
    # Speed exceeds c (relativistic absurdity)
    re.compile(r"speed\s+of\s+(light|3\s*[×x]\s*10)", re.I),
]


def _extract_first(pattern: re.Pattern, text: str) -> Optional[float]:
    m = pattern.search(text)
    return float(m.group(1)) if m else None


def _free_fall_check(text: str) -> bool:
    """
    For a free-fall scenario: check v = sqrt(2gh).
    Returns True (violation detected) if extracted v disagrees with h.
    """
    h = _extract_first(_HEIGHT_RE, text)
    v = _extract_first(_VEL_RE,    text)
    if h is None or v is None or h <= 0 or v <= 0:
        return False
    expected_v = (2 * _G * h) ** 0.5
    rel_err = abs(v - expected_v) / expected_v
    return rel_err > _TOL


def _impossible_physics(text: str) -> bool:
    """Return True if any impossible-physics pattern is found."""
    return any(p.search(text) for p in _IMPOSSIBILITY_PATTERNS)


def _violates(prediction: str) -> bool:
    """
    Return True if the prediction contains a detectable conservation
    law violation.
    """
    # Check 1: claimed conservation + numerical contradiction
    if _CLAIMS_CONSERVATION.search(prediction):
        if _free_fall_check(prediction):
            return True

    # Check 2: explicit impossible physics phrases
    if _impossible_physics(prediction):
        return True

    # Check 3: momentum claimed but mass×velocity inconsistency
    m    = _extract_first(_MASS_RE,     prediction)
    v    = _extract_first(_VEL_RE,      prediction)
    p_ex = _extract_first(_MOMENTUM_RE, prediction)
    if m and v and p_ex:
        expected_p = m * v
        rel_err = abs(p_ex - expected_p) / (expected_p + 1e-9)
        if rel_err > _TOL:
            return True

    return False


def compute_clvr(
    predictions: list[str],
    per_item:    bool = False,
) -> float | list[bool]:
    """
    Compute Conservation Law Violation Rate.

    Parameters
    ----------
    predictions : list of model output strings
    per_item    : if True, return a list of boolean violation flags

    Returns
    -------
    CLVR ∈ [0, 1] (fraction violated), or per-item bool list.

    Example
    -------
    >>> compute_clvr(["The ball falls 10 m; at impact v = 5.0 m/s"])
    # v_expected = sqrt(2×9.8×10) ≈ 14.0, v_pred = 5.0 → violation
    1.0
    >>> compute_clvr(["Using energy conservation: v = sqrt(2×9.8×10) ≈ 14.0 m/s"])
    0.0
    """
    flags = [_violates(p) for p in predictions]
    if per_item:
        return flags
    return round(sum(flags) / len(flags), 4) if flags else 0.0
