"""Classification metrics aligned with the proposal's evaluation plan."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score, roc_curve


def auc_score(y_true: NDArray[np.int64], y_score: NDArray[np.float64]) -> float:
    """Receiver-operating-characteristic AUC."""
    return float(roc_auc_score(y_true, y_score))


def sensitivity_at_specificity(
    y_true: NDArray[np.int64],
    y_score: NDArray[np.float64],
    target_specificity: float = 0.9,
) -> float:
    """Max sensitivity achievable at specificity >= target.

    Matches the proposal's primary secondary metric (sens@90-spec). If no
    threshold achieves the target, returns 0.0.
    """
    if not 0 < target_specificity < 1:
        raise ValueError("target_specificity must be in (0, 1)")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    specificity = 1.0 - fpr
    eligible = specificity >= target_specificity
    if not np.any(eligible):
        return 0.0
    return float(tpr[eligible].max())


def retained_feature_count(coefs_or_pips: NDArray[np.float64], threshold: float) -> int:
    """Generic counter: how many features exceed threshold."""
    return int(np.sum(np.abs(coefs_or_pips) > threshold))
