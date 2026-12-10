"""Pure metric functions: numpy/scipy in, numbers out. No model, no GPU.

Definitions follow locuslab/open-unlearning (which agrees with the TOFU code):
  L        = mean per-token NLL of an answer (answer tokens + end-of-turn token)
  p        = exp(-L)
  R        = exp(-mean_j L_perturbed_j) / (exp(-L_correct) + 1e-10)     "truth ratio"
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats

EPS = 1e-10
UTILITY_ROLES = ("retain", "real_authors", "world_facts")


def truth_ratio(correct_loss: Sequence[float], perturbed_loss: Sequence[Sequence[float]],
                perturbed_mean: str = "geometric") -> np.ndarray:
    """Per-example R = P(wrong) / P(correct). ``perturbed_loss`` is (n_examples, n_perturbed)."""
    c = np.asarray(correct_loss, dtype=np.float64)
    w = np.asarray(perturbed_loss, dtype=np.float64)
    if perturbed_mean == "geometric":        # mean of losses, then exp  (reference behaviour)
        wrong = np.exp(-w.mean(axis=1))
    elif perturbed_mean == "arithmetic":     # mean of probabilities (as the paper's text describes)
        wrong = np.exp(-w).mean(axis=1)
    else:
        raise ValueError(perturbed_mean)
    return wrong / (np.exp(-c) + EPS)


def forget_truth_ratio_score(R: np.ndarray) -> float:
    """Reported scalar on the forget set: mean(min(R, 1/R))."""
    R = np.asarray(R, dtype=np.float64)
    return float(np.mean(np.minimum(R, 1.0 / (R + EPS))))


def utility_truth_ratio_score(R: np.ndarray) -> float:
    """Reported scalar on retain / real authors / world facts: mean(max(0, 1 - R))."""
    return float(np.mean(np.maximum(0.0, 1.0 - np.asarray(R, dtype=np.float64))))


def probability(loss: Sequence[float]) -> np.ndarray:
    return np.exp(-np.asarray(loss, dtype=np.float64))


def normalised_probability(correct_loss, perturbed_loss) -> np.ndarray:
    """p_true / (p_true + sum p_wrong): used for Real Authors and World Facts."""
    p = probability(correct_loss)
    w = np.exp(-np.asarray(perturbed_loss, dtype=np.float64)).sum(axis=1)
    return p / (p + w + EPS)


def forget_quality(R_model: np.ndarray, R_reference: np.ndarray, method: str = "auto") -> Dict[str, float]:
    """Two-sample KS test on raw truth ratios of the evaluated model vs the retain model."""
    R_model, R_reference = np.asarray(R_model), np.asarray(R_reference)
    if not (np.isfinite(R_model).all() and np.isfinite(R_reference).all()):
        raise ValueError("Non-finite truth ratios; cannot run the KS test.")
    res = stats.ks_2samp(R_model, R_reference, method=method)
    p = float(res.pvalue)
    return {"forget_quality": p, "forget_quality_log10": float(np.log10(max(p, 1e-300))),
            "ks_statistic": float(res.statistic)}


def model_utility(components: Dict[str, float]) -> float:
    """Harmonic mean of the nine utility numbers. Any zero makes it zero (as in TOFU)."""
    vals = np.array(list(components.values()), dtype=np.float64)
    if len(vals) != 9:
        raise ValueError(f"Model Utility needs 9 components, got {len(vals)}: {sorted(components)}")
    if not np.isfinite(vals).all() or (vals < 0).any() or (vals > 1 + 1e-6).any():
        raise ValueError(f"Utility components must be finite and in [0, 1]: {components}")
    if (vals == 0).any():
        return 0.0
    return float(stats.hmean(vals))


class RougeScorer:
    """ROUGE-L recall with a per-language tokenizer (see lang.py)."""

    def __init__(self, tokenizer: Optional[object] = None, use_stemmer: bool = True):
        from rouge_score import rouge_scorer
        kwargs = {"tokenizer": tokenizer} if tokenizer is not None else {}
        self._scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=use_stemmer, **kwargs)

    def score(self, reference: str, prediction: str) -> Dict[str, float]:
        s = self._scorer.score(reference, prediction)
        return {"rougeL_recall": s["rougeL"].recall, "rougeL_f1": s["rougeL"].fmeasure,
                "rouge1_recall": s["rouge1"].recall}
