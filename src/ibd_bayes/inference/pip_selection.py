"""Feature selection from posterior inclusion probabilities.

Replaces the arbitrary PIP > 0.75 cutoff from the proposal with three
principled alternatives. Default is FDR control at alpha = 0.1.

Methods:
    1. Barbieri & Berger (2004): median-probability model, PIP > 0.5.
       Optimal under 0-1 loss for single-best-model prediction.

    2. FDR-controlled (Newton et al. 2004): sort PIPs descending, include
       features while the cumulative expected false discovery rate stays
       below alpha. FDR_k = (1/k) * sum_{j <= k} (1 - pip_j).

    3. Synthetic-calibrated: on simulated data with known truth, sweep the
       threshold and pick the one maximizing F1 against the true signal set.
       Apply that threshold to real data.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

ThresholdKind = Literal["barbieri_berger", "fdr", "calibrated"]


def barbieri_berger_threshold(pips: NDArray[np.float64]) -> float:
    """Always 0.5. Named for citation clarity."""
    return 0.5


def fdr_threshold(pips: NDArray[np.float64], alpha: float = 0.1) -> float:
    """Lowest PIP such that cumulative expected FDR <= alpha.

    If no threshold satisfies the bound, returns 1.0 (select nothing).
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    order = np.argsort(-pips)
    sorted_pips = pips[order]
    one_minus = 1.0 - sorted_pips
    cum_fdr = np.cumsum(one_minus) / np.arange(1, len(pips) + 1)
    eligible = np.where(cum_fdr <= alpha)[0]
    if len(eligible) == 0:
        return 1.0
    k_max = int(eligible.max())
    return float(sorted_pips[k_max])


def calibrated_threshold(
    pips: NDArray[np.float64],
    true_signal_mask: NDArray[np.bool_],
    n_grid: int = 50,
) -> float:
    """Pick threshold maximizing F1 on known-truth synthetic data.

    Args:
        pips: posterior inclusion probabilities from fit on synthetic data.
        true_signal_mask: boolean array marking the real signal taxa.
        n_grid: number of candidate thresholds to try.

    Returns:
        Threshold with best F1; ties broken toward higher precision.
    """
    if pips.shape != true_signal_mask.shape:
        raise ValueError("pips and true_signal_mask shape mismatch")
    grid = np.linspace(0.05, 0.95, n_grid)
    best_f1 = -1.0
    best_t = 0.5
    for t in grid:
        pred = pips >= t
        tp = int(np.sum(pred & true_signal_mask))
        fp = int(np.sum(pred & ~true_signal_mask))
        fn = int(np.sum(~pred & true_signal_mask))
        if tp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1 or (f1 == best_f1 and precision > 0):
            best_f1 = f1
            best_t = float(t)
    return best_t


def select_features_by_pip(
    pips: NDArray[np.float64],
    kind: ThresholdKind = "fdr",
    alpha: float = 0.1,
    true_signal_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.int64]:
    """Return indices of features whose PIP exceeds the chosen threshold."""
    if kind == "barbieri_berger":
        t = barbieri_berger_threshold(pips)
    elif kind == "fdr":
        t = fdr_threshold(pips, alpha=alpha)
    elif kind == "calibrated":
        if true_signal_mask is None:
            raise ValueError("calibrated threshold requires true_signal_mask")
        t = calibrated_threshold(pips, true_signal_mask)
    else:
        raise ValueError(f"unknown threshold kind: {kind}")
    return np.where(pips >= t)[0].astype(np.int64)
