"""
BERTScore Wrapper
=================
Wraps the bert-score library with the settings used in the paper:
  model:  roberta-large
  layer:  17
  metric: F1

Reference: Zhang et al. (2020) — https://arxiv.org/abs/1904.09675
"""

from __future__ import annotations
from typing import Union


def compute_bertscore(
    predictions: list[str],
    references:  list[str],
    model_type:  str  = "roberta-large",
    num_layers:  int  = 17,
    per_item:    bool = False,
    verbose:     bool = False,
) -> Union[float, list[float]]:
    """
    Compute BERTScore F1 between predictions and references.

    Parameters
    ----------
    predictions : list of generated strings
    references  : list of reference strings
    model_type  : HuggingFace model identifier (paper uses 'roberta-large')
    num_layers  : which layer to use for embeddings (paper uses 17)
    per_item    : if True, return list of per-item F1 scores
    verbose     : if True, show progress bar

    Returns
    -------
    Mean BERTScore F1 float, or list if per_item=True.

    Example
    -------
    >>> compute_bertscore(
    ...     ["The speed at impact is approximately 14.0 m/s"],
    ...     ["14.0 m/s using conservation of energy"]
    ... )
    0.891
    """
    try:
        from bert_score import score as _bert_score
    except ImportError:
        raise ImportError(
            "bert-score is required: pip install bert-score"
        )

    _, _, F1 = _bert_score(
        predictions,
        references,
        model_type=model_type,
        num_layers=num_layers,
        verbose=verbose,
        lang="en",
    )

    f1_list = F1.tolist()
    if per_item:
        return [round(f, 4) for f in f1_list]
    return round(sum(f1_list) / len(f1_list), 4)
