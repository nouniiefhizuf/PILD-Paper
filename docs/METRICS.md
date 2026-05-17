# Metric Definitions

This document provides the formal definitions of the four evaluation metrics
used in the paper. All implementations are in [`src/metrics/`](../src/metrics/).

---

## 1. Physical Reasoning Accuracy (PRA)

**Definition.** For multiple-choice items, PRA is the fraction of correct letter choices. For numeric items, a generated answer $\hat{y}$ is considered correct if

$$\frac{|\hat{y} - y^*|}{|y^*|} \leq \tau$$

where $y^*$ is the ground-truth value and $\tau = 0.05$ (5% relative tolerance, as used in the paper). For near-zero references ($|y^*| < 10^{-9}$), the answer is correct iff $|\hat{y}| < 10^{-6}$.

For free-text items where no numeric value is extractable, normalised exact-match after lowercasing and whitespace normalisation is used.

**Implementation:** [`src/metrics/pra.py`](../src/metrics/pra.py)

**Range:** [0, 1] — higher is better.

---

## 2. BERTScore F₁

**Definition.** We use the BERTScore F₁ metric (Zhang et al., 2020) to evaluate semantic similarity between generated explanations and reference explanations:

$$\text{BERTScore}_{F_1}(\hat{y}, y^*) = 2 \cdot \frac{P_{\text{BERT}} \cdot R_{\text{BERT}}}{P_{\text{BERT}} + R_{\text{BERT}}}$$

where precision $P_{\text{BERT}}$ and recall $R_{\text{BERT}}$ are computed using contextual embeddings from **RoBERTa-Large** at layer 17.

**Paper settings:**
- Model: `roberta-large`
- Layer: 17
- Language: `en`

**Implementation:** [`src/metrics/bert.py`](../src/metrics/bert.py)

**Range:** [0, 1] — higher is better.

---

## 3. Physical Consistency Score (PCS)

**Definition.** PCS is a heuristic-based scorer that awards one point each for three physical markers present in the generated response:

| Marker | Check |
|--------|-------|
| **M1** | Energy balance equation present (e.g. $KE$, $PE$, $mgh$, "conservation of energy") |
| **M2** | Momentum conservation stated or used (e.g. $p = mv$, "momentum", $\Sigma F_{\text{ext}}$) |
| **M3** | Final answer has correct SI units (m/s, N, J, kg, rad/s, Pa, etc.) |

$$\text{PCS} = \frac{M_1 + M_2 + M_3}{3}$$

**Validation.** PCS was validated against human raters on 200 randomly sampled items. Inter-annotator agreement: Cohen's κ = 0.84.

**Known limitation.** PCS detects the *presence* of physical equations but cannot verify algebraic correctness. A symbolic execution layer is planned as future work.

**Implementation:** [`src/metrics/pcs.py`](../src/metrics/pcs.py)

**Range:** [0, 1] — higher is better.

---

## 4. Conservation Law Violation Rate (CLVR)

**Definition.** CLVR measures the fraction of free-text answers in which the generated trajectory violates at least one analytically verifiable conservation law.

A response is flagged as **violating** if any of the following conditions holds:

1. **Energy-momentum contradiction.** The response claims conservation holds but the extracted numeric values are inconsistent with the relevant conservation equation (relative error > 10%).

2. **Explicit impossible physics.** The response contains phrases indicating physically impossible behaviour (e.g. "accelerates without force", "energy created from nothing", "kinetic energy is negative").

3. **Momentum inconsistency.** Extracted mass × velocity differs from an explicitly stated momentum value by more than 10%.

$$\text{CLVR} = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}[\text{response}_i \text{ violates a conservation law}]$$

**Note.** For purely qualitative responses (Tier-1) where no numeric values are extractable, CLVR defaults to 0 (no detectable violation).

**Implementation:** [`src/metrics/clvr.py`](../src/metrics/clvr.py)

**Range:** [0, 1] — lower is better.

---

## 5. Formal PDE Metric (paper Appendix B)

For the SimVignette Tier-4 items with analytical ground-truth trajectories, we also report the Physical Deviation Error:

$$\text{PDE}(\hat{\tau}, \tau^*) = \frac{1}{T \cdot N_{\text{obj}}} \sum_{t=1}^{T} \sum_{i=1}^{N_{\text{obj}}} \left\| \frac{\hat{\mathbf{c}}_{i,t} - \mathbf{c}^*_{i,t}}{\|\mathbf{c}^*_{i,t}\|_2 + \epsilon} \right\|_2 + |\hat{\theta}_{i,t} - \theta^*_{i,t}|$$

where $\mathbf{c}_{i,t} \in \mathbb{R}^3$ is the centroid position and $\theta_{i,t}$ is the rotation angle of object $i$ at time $t$.

---

## References

- Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). BERTScore: Evaluating Text Generation with BERT. *ICLR 2020*.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
