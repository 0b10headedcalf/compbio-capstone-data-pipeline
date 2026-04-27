"""Synthetic metagenomic count generator with known ground truth.

Design goal: produce data where naive Gaussian-friendly methods don't
trivially succeed. Compositional structure (Dirichlet-Multinomial) + sparse
signal on a small subset of taxa + optional nonlinear interactions between
pairs of true-signal taxa to stress-test the polynomial stage.

This module scaffolds the generator. The three decisions below are YOURS to
make — see `docs/polynomial_design.md` and the TODO blocks in
`_build_log_odds` and `_sample_dispersion`. Document your choices in the
design doc.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SimulationParams:
    """Controls for synthetic cohort generation.

    Args:
        n_samples: total cohort size (cases + controls).
        n_taxa: total dimensionality (p). Default 1500 mirrors real cohorts.
        n_signal: number of truly associated taxa. Sparse truth (k << p).
        class_balance: fraction of samples labeled 1 (case). Realistic IBD
            prevalence in study cohorts is 0.3-0.5; 0.5 for balanced CV power.
        effect_size: log-odds magnitude per unit-CLR of each true taxon.
        interaction_pairs: number of pairs of true-signal taxa with a
            nonlinear cross-term. Set > 0 to justify the polynomial stage.
        total_counts_mean: mean library size (sequencing depth).
        total_counts_sd: lognormal sd for library size variation.
        dirichlet_concentration: higher = less dispersion across samples.
        seed: RNG seed.
    """

    n_samples: int = 400
    n_taxa: int = 1500
    n_signal: int = 20
    class_balance: float = 0.5
    effect_size: float = 1.2
    interaction_pairs: int = 3
    interaction_strength: float = 0.8
    total_counts_mean: float = 1e6
    total_counts_sd: float = 0.3
    dirichlet_concentration: float = 5.0
    dispersion_lognormal_sigma: float = 0.5
    # Batch effects: simulate cohort heterogeneity (e.g. multi-site studies).
    # `n_batches` >= 2 enables systematic per-batch shifts on a random subset
    # of taxa. Set `batch_effect_strength` = 0 to disable while keeping labels.
    n_batches: int = 1
    batch_effect_strength: float = 0.0
    batch_affected_fraction: float = 0.2
    # Zero-inflation: extra Bernoulli dropout on each (sample, taxon) cell to
    # match the 70-95% zero rate seen in real metagenomics. The Dirichlet-
    # Multinomial alone underdelivers zeros. `zero_inflation_prob` is the
    # global dropout rate; rare taxa get higher effective dropout via
    # `zero_inflation_rarity_weight` (multiplies prob by 1/sqrt(base_alpha)).
    zero_inflation_prob: float = 0.0
    zero_inflation_rarity_weight: float = 0.0
    seed: int = 42
    signal_indices: tuple[int, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SimulatedCohort:
    """Container for a simulated cohort plus ground truth for evaluation."""

    counts: NDArray[np.int64]
    labels: NDArray[np.int64]
    signal_indices: NDArray[np.int64]
    interaction_indices: NDArray[np.int64]
    true_coefficients: NDArray[np.float64]
    params: SimulationParams
    batch_ids: NDArray[np.int64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    batch_affected_taxa: NDArray[np.int64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )


def simulate_metagenomic_counts(params: SimulationParams) -> SimulatedCohort:
    """Generate a synthetic cohort with known sparse signal.

    Flow:
        1. Draw a base community composition (Dirichlet prior).
        2. Pick signal taxa; assign coefficients.
        3. Sample per-sample compositions with class-dependent log-odds.
        4. Draw total read counts per sample (lognormal).
        5. Multinomial sample reads given composition and library size.

    Returns:
        SimulatedCohort with counts, labels, and ground truth for evaluation.
    """
    rng = np.random.default_rng(params.seed)

    # Base community: mild power-law composition, typical of gut microbiota.
    base_alpha = _powerlaw_alpha(params.n_taxa, rng)

    # Pick signal taxa — deterministic if provided, random otherwise.
    if params.signal_indices:
        signal_idx = np.array(params.signal_indices, dtype=np.int64)
    else:
        signal_idx = rng.choice(params.n_taxa, size=params.n_signal, replace=False).astype(
            np.int64
        )

    # Coefficients: sign-balanced, magnitude = effect_size.
    signs = rng.choice([-1.0, 1.0], size=params.n_signal)
    true_coefs = np.zeros(params.n_taxa, dtype=np.float64)
    true_coefs[signal_idx] = params.effect_size * signs

    # Pairs for interaction terms — drawn from the signal set.
    interaction_idx = _sample_interaction_pairs(signal_idx, params.interaction_pairs, rng)

    # Assign class labels.
    n_cases = int(round(params.n_samples * params.class_balance))
    labels = np.concatenate(
        [np.ones(n_cases, dtype=np.int64), np.zeros(params.n_samples - n_cases, dtype=np.int64)]
    )
    rng.shuffle(labels)

    dispersion = _sample_dispersion(
        params.n_samples, params.dispersion_lognormal_sigma, rng
    )

    batch_ids, batch_affected_taxa, batch_log_shifts = _sample_batch_effects(
        n_samples=params.n_samples,
        n_taxa=params.n_taxa,
        n_batches=params.n_batches,
        affected_fraction=params.batch_affected_fraction,
        strength=params.batch_effect_strength,
        rng=rng,
    )

    counts = np.zeros((params.n_samples, params.n_taxa), dtype=np.int64)
    for i in range(params.n_samples):
        alpha_i = _perturb_alpha_for_class(
            base_alpha=base_alpha,
            label=int(labels[i]),
            signal_idx=signal_idx,
            coefs=true_coefs[signal_idx],
            interaction_idx=interaction_idx,
            concentration=params.dirichlet_concentration * dispersion[i],
            interaction_strength=params.interaction_strength,
            rng=rng,
        )
        if batch_log_shifts is not None:
            alpha_i = alpha_i * np.exp(batch_log_shifts[batch_ids[i]])
        proportions = rng.dirichlet(alpha_i)
        total = int(rng.lognormal(mean=np.log(params.total_counts_mean), sigma=params.total_counts_sd))
        counts[i] = rng.multinomial(total, proportions)

    if params.zero_inflation_prob > 0.0:
        counts = _apply_zero_inflation(
            counts=counts,
            base_alpha=base_alpha,
            base_prob=params.zero_inflation_prob,
            rarity_weight=params.zero_inflation_rarity_weight,
            rng=rng,
        )

    return SimulatedCohort(
        counts=counts,
        labels=labels,
        signal_indices=signal_idx,
        interaction_indices=interaction_idx,
        true_coefficients=true_coefs,
        params=params,
        batch_ids=batch_ids,
        batch_affected_taxa=batch_affected_taxa,
    )


def _powerlaw_alpha(n_taxa: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Dirichlet concentration vector shaped like a typical gut microbiome."""
    ranks = np.arange(1, n_taxa + 1, dtype=np.float64)
    base = ranks ** -1.2
    base = base / base.sum() * n_taxa
    return base * rng.uniform(0.8, 1.2, size=n_taxa)


def _sample_interaction_pairs(
    signal_idx: NDArray[np.int64],
    n_pairs: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Pick n_pairs disjoint (i, j) pairs from the signal set."""
    if n_pairs == 0 or len(signal_idx) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    max_pairs = len(signal_idx) // 2
    n_pairs = min(n_pairs, max_pairs)
    shuffled = signal_idx.copy()
    rng.shuffle(shuffled)
    return shuffled[: 2 * n_pairs].reshape(-1, 2)


def _perturb_alpha_for_class(
    *,
    base_alpha: NDArray[np.float64],
    label: int,
    signal_idx: NDArray[np.int64],
    coefs: NDArray[np.float64],
    interaction_idx: NDArray[np.int64],
    concentration: float,
    interaction_strength: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Shift Dirichlet concentration for signal taxa based on class label.

    Design (Decision 1, option b — see docs/polynomial_design.md):
        - Additive log-fold on signal taxa: `alpha[signal] *= exp(coef*label)`.
        - Pairwise boost on interaction pairs when label == 1: for each
          (i, j), `alpha[i] *= exp(strength)` and `alpha[j] *= exp(strength)`.
          Makes the log-odds of class depend on a product of taxa
          abundances — a nonlinear signal the polynomial stage should
          recover and LASSO/ridge should miss.
    """
    alpha = base_alpha.copy() * concentration
    alpha[signal_idx] *= np.exp(coefs * label)

    if label == 1 and interaction_idx.size > 0:
        factor = np.exp(interaction_strength)
        for i, j in interaction_idx:
            alpha[i] *= factor
            alpha[j] *= factor

    return alpha


def _sample_dispersion(
    n_samples: int,
    sigma: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Per-sample multiplicative scale on the Dirichlet concentration.

    Design (Decision 2, lognormal — see docs/polynomial_design.md). Draws
    `n_samples` iid lognormal(0, sigma) values with mean normalized to 1,
    so the cohort-average concentration matches the nominal value while
    individual samples see heterogeneous dispersion.

    `sigma = 0` collapses to the constant-dispersion baseline.
    """
    if sigma <= 0:
        return np.ones(n_samples, dtype=np.float64)
    raw = rng.lognormal(mean=0.0, sigma=sigma, size=n_samples)
    return raw / raw.mean()


def _sample_batch_effects(
    *,
    n_samples: int,
    n_taxa: int,
    n_batches: int,
    affected_fraction: float,
    strength: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64] | None]:
    """Assign each sample to a batch and draw per-batch log-fold shifts.

    Models the systematic taxa-specific bias seen across multi-site studies
    (DNA kit, sequencer calibration, bioinformatics versions). A subset of
    taxa is "batch-affected"; for those taxa each batch gets a Normal(0,
    strength) log-shift applied multiplicatively to the Dirichlet alpha.

    Returns (batch_ids, affected_taxa, log_shifts) where `log_shifts` has
    shape (n_batches, n_taxa) or is None when batch effects are disabled.
    """
    if n_batches <= 1 or strength <= 0.0 or affected_fraction <= 0.0:
        return (
            np.zeros(n_samples, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            None,
        )
    batch_ids = rng.integers(0, n_batches, size=n_samples).astype(np.int64)
    n_affected = max(1, int(round(n_taxa * affected_fraction)))
    affected = rng.choice(n_taxa, size=n_affected, replace=False).astype(np.int64)
    log_shifts = np.zeros((n_batches, n_taxa), dtype=np.float64)
    log_shifts[:, affected] = rng.normal(0.0, strength, size=(n_batches, n_affected))
    # Reference batch (id 0) anchored at zero so shifts are relative.
    log_shifts[0, :] = 0.0
    return batch_ids, affected, log_shifts


def _apply_zero_inflation(
    *,
    counts: NDArray[np.int64],
    base_alpha: NDArray[np.float64],
    base_prob: float,
    rarity_weight: float,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Apply Bernoulli dropout per (sample, taxon) cell.

    Real shotgun metagenomics shows 70-95% zero rates that the Dirichlet-
    Multinomial alone underdelivers. Dropout per cell with probability
        p_ij = clip(base_prob * (1 + rarity_weight / sqrt(alpha_j_norm)), 0, 1)
    where alpha_j_norm is normalized so the median taxon has weight 1.
    Higher `rarity_weight` makes rare taxa even more zero-prone.
    """
    if base_prob <= 0.0:
        return counts
    alpha_norm = base_alpha / np.median(base_alpha)
    if rarity_weight > 0.0:
        per_taxon = base_prob * (1.0 + rarity_weight / np.sqrt(alpha_norm))
    else:
        per_taxon = np.full_like(alpha_norm, base_prob)
    per_taxon = np.clip(per_taxon, 0.0, 1.0)
    keep = rng.random(counts.shape) >= per_taxon[None, :]
    return (counts * keep).astype(np.int64)
