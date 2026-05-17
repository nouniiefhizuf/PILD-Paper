"""
P1–P9 Prompt Templates
======================
Nine graded prompt levels for physics-informed LLM evaluation.
Each level adds exactly one physics-grounding element to the prior.

Usage:
    from src.prompts.templates import get_prompt
    prompt = get_prompt(level=7, question="A ball falls from 10 m...")
    # → {"system": "...", "user": "..."}
"""

from __future__ import annotations
from typing import Optional


# ── Shared components ────────────────────────────────────────────────────────

_PHYSICIST_ROLE = (
    "You are an expert physicist with deep knowledge of classical mechanics, "
    "thermodynamics, and fluid dynamics."
)

_WORLD_CLASS_ROLE = (
    "You are a world-class physicist and science educator. You reason carefully "
    "about physical systems, always checking conservation laws, dimensional "
    "consistency, and physical plausibility of your answers."
)

_CONSERVATION_LAWS = """\
REMINDER — The relevant conservation laws are:
  • Conservation of energy:          E_total = KE + PE = constant
  • Conservation of linear momentum: ΣF_ext = dp/dt  (= 0 if no external forces)
  • Conservation of mass:            dρ/dt + ∇·(ρv) = 0
  • Conservation of angular momentum: τ_ext = dL/dt

Think step by step, referencing these laws where appropriate."""

_COT_SCAFFOLD = """\
Solve this physics problem using the following structured approach:

STEP 1 – Identify Laws: State which physical law(s) govern this system
  (e.g. Newton's second law, conservation of energy, continuity equation).

STEP 2 – Write Equations: Express the relevant equations in symbolic form.
  Check that your equations are dimensionally consistent.

STEP 3 – Solve: Substitute known values, simplify, and compute the numerical
  answer with correct units.

FINAL ANSWER: State your answer clearly on the last line in the format:
  Answer: [value] [unit]"""

_LAGRANGIAN_CUE = """\
Where helpful, define the system's generalised coordinates qᵢ, express the
kinetic energy T and potential energy V, form the Lagrangian ℒ = T − V, and
derive the equations of motion via the Euler–Lagrange equations:
  d/dt(∂ℒ/∂q̇ᵢ) − ∂ℒ/∂qᵢ = Qᵢ
where Qᵢ are any non-conservative generalised forces."""

_EXAMPLE_SHOT = """\
Study this analogical example before solving:

[EXAMPLE]
Problem: A 0.5 kg pendulum of length 1 m is released from 30°. Find its
         speed at the lowest point.
  Step 1 – Law: Conservation of energy (frictionless).
  Step 2 – Equations: mgh = ½mv²;  h = L(1 − cos θ)
           ⟹ v = √(2gL(1 − cos 30°)) = √(2 × 9.8 × 1 × 0.134) = 1.62 m/s
  Step 3 – Answer: 1.62 m/s at the lowest point.

Now solve the following using the same structured approach (Steps 1–3),
applying Lagrangian mechanics where the system has multiple bodies, and
verify your answer against conservation of energy and momentum."""


# ── Template definitions ─────────────────────────────────────────────────────

_TEMPLATES: dict[int, dict] = {
    1: {
        # Zero-shot bare — no system prompt, no instruction
        "name": "Zero-shot bare",
        "system": None,
        "user_prefix": "",
        "user_suffix": "",
        "extra_tokens": 0,
    },
    2: {
        # Zero-shot instructed
        "name": "Zero-shot instructed",
        "system": None,
        "user_prefix": "Answer the following physics question clearly and concisely.\n\n",
        "user_suffix": "",
        "extra_tokens": 8,
    },
    3: {
        # Role priming
        "name": "Role priming",
        "system": _PHYSICIST_ROLE,
        "user_prefix": "",
        "user_suffix": "",
        "extra_tokens": 11,
    },
    4: {
        # Role + step instruction
        "name": "Role + step instruction",
        "system": _PHYSICIST_ROLE,
        "user_prefix": "Think step by step before giving your final answer.\n\n",
        "user_suffix": "",
        "extra_tokens": 17,
    },
    5: {
        # Conservation law citation
        "name": "Conservation law citation",
        "system": _PHYSICIST_ROLE,
        "user_prefix": _CONSERVATION_LAWS + "\n\n",
        "user_suffix": "",
        "extra_tokens": 48,
    },
    6: {
        # Dimensional analysis scaffold
        "name": "Dimensional analysis scaffold",
        "system": _PHYSICIST_ROLE,
        "user_prefix": (
            "Step 1: Identify all relevant physical quantities, their symbols, "
            "and SI units.\n"
            "Step 2: Check dimensional consistency of your equations.\n"
            "Step 3: Solve the problem.\n\n"
        ),
        "user_suffix": "",
        "extra_tokens": 71,
    },
    7: {
        # Physics chain-of-thought
        "name": "Physics CoT",
        "system": _PHYSICIST_ROLE,
        "user_prefix": _COT_SCAFFOLD + "\n\n",
        "user_suffix": "",
        "extra_tokens": 139,
    },
    8: {
        # Lagrangian formulation cue
        "name": "Lagrangian formulation cue",
        "system": _PHYSICIST_ROLE,
        "user_prefix": _COT_SCAFFOLD + "\n\n" + _LAGRANGIAN_CUE + "\n\n",
        "user_suffix": "",
        "extra_tokens": 224,
    },
    9: {
        # Full Physics-Informed CoT
        "name": "Full Physics-Informed CoT",
        "system": _WORLD_CLASS_ROLE,
        "user_prefix": _EXAMPLE_SHOT + "\n\n",
        "user_suffix": (
            "\n\nVerify your final answer against conservation of energy "
            "and momentum before submitting."
        ),
        "extra_tokens": 312,
    },
}


# ── Public API ────────────────────────────────────────────────────────────────

def get_prompt(level: int, question: str) -> dict[str, Optional[str]]:
    """
    Build a prompt dict for a given level and question.

    Args:
        level:    Integer 1–9 selecting the prompt template.
        question: The physics question string.

    Returns:
        dict with keys "system" (str or None) and "user" (str).

    Example:
        >>> p = get_prompt(7, "A 5 kg ball falls 10 m from rest. Speed at impact?")
        >>> p["system"]
        'You are an expert physicist...'
        >>> p["user"]
        'Solve this physics problem using...'
    """
    if level not in _TEMPLATES:
        raise ValueError(f"Prompt level must be 1–9, got {level}.")
    t = _TEMPLATES[level]
    return {
        "system": t["system"],
        "user":   t["user_prefix"] + question + t["user_suffix"],
        "level":  level,
        "name":   t["name"],
        "extra_tokens": t["extra_tokens"],
    }


def get_all_prompts(question: str) -> list[dict]:
    """Return prompts for all 9 levels for a given question."""
    return [get_prompt(level, question) for level in range(1, 10)]


def list_levels() -> None:
    """Print a summary of all nine prompt levels."""
    print(f"{'Level':<6} {'Name':<30} {'Extra tokens':>12}")
    print("─" * 52)
    for lvl, t in _TEMPLATES.items():
        print(f"P{lvl:<5} {t['name']:<30} {t['extra_tokens']:>12}")
