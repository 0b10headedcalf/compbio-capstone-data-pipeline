"""Compositional data transforms for microbiome abundances.

Microbiome counts live on the simplex (sum-to-constant constraint). Raw
abundances give spurious correlations; Aitchison geometry via CLR/ILR is the
standard fix. All transforms here are pure and side-effect-free so they can be
used safely inside a cross-validation fold.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def add_pseudocount(
    counts: NDArray[np.float64],
    eps: float = 0.5,
) -> NDArray[np.float64]:
    """Replace zeros with a small pseudocount.

    Uses a simple additive replacement. For more principled zero-handling,
    see Martin-Fernandez et al. 2015 (multiplicative lognormal replacement).

    Args:
        counts: shape (n_samples, n_taxa), non-negative counts or proportions.
        eps: pseudocount added wherever counts are zero. Must be > 0.

    Returns:
        Array with same shape, zeros replaced by eps.
    """
    if eps <= 0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if np.any(counts < 0):
        raise ValueError("counts must be non-negative")
    out = counts.astype(np.float64, copy=True)
    out[out == 0] = eps
    return out


def clr_transform(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Centered log-ratio transform.

    CLR maps the simplex to a hyperplane in R^D where ordinary multivariate
    stats become valid. Each row of the output sums to zero.

    Formula per sample x: clr(x)_i = log(x_i) - mean_j(log(x_j))

    Args:
        counts: shape (n_samples, n_taxa), strictly positive. Use
            `add_pseudocount` first if zeros are present.

    Returns:
        CLR-transformed array, same shape. Each row sums to zero (up to
        floating-point precision).
    """
    if np.any(counts <= 0):
        raise ValueError(
            "clr_transform requires strictly positive input; "
            "apply add_pseudocount first"
        )
    log_counts = np.log(counts)
    return log_counts - log_counts.mean(axis=1, keepdims=True)


def ilr_transform(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Isometric log-ratio transform via a Helmert-like orthonormal basis.

    ILR maps the simplex to R^(D-1) isometrically. Unlike CLR, the result has
    full rank, so downstream models that assume non-singular covariance can
    use it directly. Less interpretable per-coordinate than CLR.

    Args:
        counts: shape (n_samples, n_taxa), strictly positive.

    Returns:
        ILR-transformed array, shape (n_samples, n_taxa - 1).
    """
    if np.any(counts <= 0):
        raise ValueError(
            "ilr_transform requires strictly positive input; "
            "apply add_pseudocount first"
        )
    d = counts.shape[1]
    basis = _helmert_basis(d)
    log_counts = np.log(counts)
    return log_counts @ basis.T


def _helmert_basis(d: int) -> NDArray[np.float64]:
    """Orthonormal contrast matrix, shape (d-1, d). Rows sum to zero."""
    basis = np.zeros((d - 1, d), dtype=np.float64)
    for i in range(d - 1):
        k = i + 1
        coef = 1.0 / np.sqrt(k * (k + 1))
        basis[i, : k] = coef
        basis[i, k] = -k * coef
    return basis
