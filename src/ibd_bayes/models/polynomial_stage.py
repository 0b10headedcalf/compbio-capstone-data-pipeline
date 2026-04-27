"""Polynomial logistic regression on horseshoe-retained taxa.

Stage 2 of the pipeline. Takes a CLR-transformed feature subset chosen by
PIP-based selection and fits a polynomial expansion, then refits a
horseshoe logistic on the expanded matrix.

LEARNING-MODE CONTRIBUTION POINT
================================
Three design choices live in this file. They shape the method's scientific
claim. Record your decisions in `docs/polynomial_design.md`.

    (1) Degree
        `degree=2` is conservative, `degree=3` gets expressive fast. Beyond
        ~50 retained taxa, degree 3 with interactions blows up to ~22k
        features.

    (2) Interactions
        `interactions=True` includes cross-products x_i * x_j. Biologically
        motivated: microbe-microbe synergy. Makes the method genuinely
        nonlinear relative to LASSO/elastic-net.

    (3) Shrinkage on poly stage
        `stage2_model="horseshoe"` preserves Bayesian uncertainty but adds
        MCMC cost. `stage2_model="elasticnet"` is a fast frequentist fallback
        for quick benchmarking. Default: horseshoe.

Implement `build_polynomial_features` to match your choice. The skeleton uses
sklearn's PolynomialFeatures as a starting point — you may need a custom
builder if you decide to exclude interactions selectively or add a basis
other than standard polynomials (e.g., B-splines per taxon, Hermite basis).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import PolynomialFeatures

from ibd_bayes.models.horseshoe import HorseshoeConfig, HorseshoeLogistic

Stage2Kind = Literal["horseshoe", "elasticnet"]


@dataclass
class PolynomialStageConfig:
    degree: int = 2
    interactions: bool = True
    stage2_model: Stage2Kind = "horseshoe"
    horseshoe: HorseshoeConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.horseshoe is None:
            self.horseshoe = HorseshoeConfig()
        if self.degree < 1:
            raise ValueError("degree must be >= 1")


def build_polynomial_features(
    X: NDArray[np.float64],
    degree: int,
    interactions: bool,
) -> tuple[NDArray[np.float64], list[str]]:
    """Expand a feature matrix into polynomial + optional interaction terms.

    Two expansion strategies (Decision 4 — see docs/polynomial_design.md):
        - `interactions=True` (default): full polynomial expansion — pure
          powers x_i^k AND cross-products x_i * x_j for mixed monomials up
          to total degree `degree`. Implemented via sklearn's default
          PolynomialFeatures.
        - `interactions=False`: pure univariate polynomial terms only
          (x_i, x_i^2, ..., x_i^degree). Useful for an ablation row.

    Args:
        X: (n_samples, n_retained_features) — CLR-transformed, already
            filtered to horseshoe-selected taxa.
        degree: polynomial degree.
        interactions: include cross-products between features.

    Returns:
        (expanded, feature_names). Names look like "t3", "t3^2", "t3 t7".
    """
    input_names = [f"t{i}" for i in range(X.shape[1])]

    if interactions:
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        expanded = poly.fit_transform(X)
        feature_names = list(poly.get_feature_names_out(input_names))
        return np.asarray(expanded, dtype=np.float64), feature_names

    # Pure-univariate expansion: concat x, x^2, ..., x^degree column-wise.
    blocks = [X**k for k in range(1, degree + 1)]
    expanded = np.concatenate(blocks, axis=1)
    feature_names = []
    for k in range(1, degree + 1):
        suffix = "" if k == 1 else f"^{k}"
        feature_names.extend([f"{n}{suffix}" for n in input_names])
    return np.asarray(expanded, dtype=np.float64), feature_names


@dataclass
class PolynomialStage:
    """Wraps feature expansion + stage-2 horseshoe logistic."""

    config: PolynomialStageConfig
    _model: HorseshoeLogistic | None = None
    _feature_names: list[str] | None = None

    def fit(
        self, X_retained: NDArray[np.float64], y: NDArray[np.int64]
    ) -> "PolynomialStage":
        expanded, names = build_polynomial_features(
            X_retained,
            degree=self.config.degree,
            interactions=self.config.interactions,
        )
        self._feature_names = names

        if self.config.stage2_model == "horseshoe":
            self._model = HorseshoeLogistic(self.config.horseshoe).fit(expanded, y)
        else:
            raise NotImplementedError(
                "Elastic-net stage-2 not wired up yet — add in baselines.py "
                "and route here when benchmarking needs it."
            )
        return self

    def predict_proba(self, X_retained: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._model is None:
            raise RuntimeError("fit() first")
        expanded, _ = build_polynomial_features(
            X_retained,
            degree=self.config.degree,
            interactions=self.config.interactions,
        )
        return self._model.predict_proba(expanded)

    def predict_proba_samples(
        self, X_retained: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if self._model is None:
            raise RuntimeError("fit() first")
        expanded, _ = build_polynomial_features(
            X_retained,
            degree=self.config.degree,
            interactions=self.config.interactions,
        )
        return self._model.predict_proba_samples(expanded)

    def top_feature_pips(self, k: int = 20) -> list[tuple[str, float]]:
        """Return top-k polynomial features ranked by PIP."""
        if self._model is None or self._feature_names is None:
            raise RuntimeError("fit() first")
        pips = self._model.posterior_inclusion_probabilities()
        order = np.argsort(-pips)[:k]
        return [(self._feature_names[i], float(pips[i])) for i in order]
