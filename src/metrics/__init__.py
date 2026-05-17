from .pra   import compute_pra
from .pcs   import compute_pcs
from .clvr  import compute_clvr
from .bert  import compute_bertscore

def compute_all_metrics(predictions, references, questions=None):
    return {
        "PRA":        compute_pra(predictions, references),
        "BERTScore":  compute_bertscore(predictions, references),
        "PCS":        compute_pcs(predictions, questions or references),
        "CLVR":       compute_clvr(predictions),
    }
