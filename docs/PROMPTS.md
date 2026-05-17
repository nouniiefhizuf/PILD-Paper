# Prompt Templates P1–P9

Full verbatim text for all nine prompt levels. `[QUESTION]` is replaced
with the actual physics question at runtime.

Each level adds exactly one physics-grounding element to the previous level.

---

## P1 — Zero-shot bare

**System:** *(none)*

**User:**
```
[QUESTION]
```

---

## P2 — Zero-shot instructed

**System:** *(none)*

**User:**
```
Answer the following physics question clearly and concisely.

[QUESTION]
```

---

## P3 — Role priming

**System:**
```
You are an expert physicist with deep knowledge of classical mechanics,
thermodynamics, and fluid dynamics.
```

**User:**
```
[QUESTION]
```

---

## P4 — Role + step instruction

**System:** *(same as P3)*

**User:**
```
Think step by step before giving your final answer.

[QUESTION]
```

---

## P5 — Conservation law citation

**System:** *(same as P3)*

**User:**
```
REMINDER — The relevant conservation laws are:
  • Conservation of energy:          E_total = KE + PE = constant
  • Conservation of linear momentum: ΣF_ext = dp/dt  (= 0 if no external forces)
  • Conservation of mass:            dρ/dt + ∇·(ρv) = 0
  • Conservation of angular momentum: τ_ext = dL/dt

Think step by step, referencing these laws where appropriate.

[QUESTION]
```

---

## P6 — Dimensional analysis scaffold

**System:** *(same as P3)*

**User:**
```
Step 1: Identify all relevant physical quantities, their symbols, and SI units.
Step 2: Check dimensional consistency of your equations.
Step 3: Solve the problem.

[QUESTION]
```

---

## P7 — Physics chain-of-thought (CoT)

**System:** *(same as P3)*

**User:**
```
Solve this physics problem using the following structured approach:

STEP 1 – Identify Laws: State which physical law(s) govern this system
  (e.g. Newton's second law, conservation of energy, continuity equation).

STEP 2 – Write Equations: Express the relevant equations in symbolic form.
  Check that your equations are dimensionally consistent.

STEP 3 – Solve: Substitute known values, simplify, and compute the numerical
  answer with correct units.

FINAL ANSWER: State your answer clearly on the last line in the format:
  Answer: [value] [unit]

[QUESTION]
```

---

## P8 — Lagrangian formulation cue

**System:** *(same as P3)*

**User:**
```
Solve this physics problem using the following structured approach:

STEP 1 – Identify Laws: ...
STEP 2 – Write Equations: ...
STEP 3 – Solve: ...
FINAL ANSWER: Answer: [value] [unit]

Where helpful, define the system's generalised coordinates qᵢ, express the
kinetic energy T and potential energy V, form the Lagrangian ℒ = T − V, and
derive the equations of motion via the Euler–Lagrange equations:
  d/dt(∂ℒ/∂q̇ᵢ) − ∂ℒ/∂qᵢ = Qᵢ
where Qᵢ are any non-conservative generalised forces.

[QUESTION]
```

---

## P9 — Full Physics-Informed CoT

**System:**
```
You are a world-class physicist and science educator. You reason carefully
about physical systems, always checking conservation laws, dimensional
consistency, and physical plausibility of your answers.
```

**User:**
```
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
verify your answer against conservation of energy and momentum.

[QUESTION]

Verify your final answer against conservation of energy and momentum
before submitting.
```

---

## Token overhead (GPT-4o tokeniser)

| Level | Extra tokens vs P1 |
|-------|--------------------|
| P1    | 0   |
| P2    | 8   |
| P3    | 11  |
| P4    | 17  |
| P5    | 48  |
| P6    | 71  |
| P7    | 139 |
| P8    | 224 |
| P9    | 312 |
