"""Classical baselines: unregularized logistic, LASSO, ridge, elastic-net.

All baselines receive CLR-transformed inputs so comparison with the Bayesian
pipeline is apples-to-apples. Hyperparameters are tuned with nested CV on
the training fold only — see pipeline/run.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV


@dataclass
class BaselineResult:
    name: str
    estimator: LogisticRegression | LogisticRegressionCV
    retained_features: int


class BaselineModels:
    """Factory for the four comparator models required by Aim 1."""

    @staticmethod
    def unregularized(seed: int = 0) -> LogisticRegression:
        return LogisticRegression(
            penalty=None, solver="lbfgs", max_iter=2000, random_state=seed
        )

    @staticmethod
    def lasso(cv: int = 5, seed: int = 0) -> LogisticRegressionCV:
        return LogisticRegressionCV(
            penalty="l1",
            solver="saga",
            cv=cv,
            scoring="roc_auc",
            max_iter=5000,
            random_state=seed,
            n_jobs=-1,
        )

    @staticmethod
    def ridge(cv: int = 5, seed: int = 0) -> LogisticRegressionCV:
        return LogisticRegressionCV(
            penalty="l2",
            solver="lbfgs",
            cv=cv,
            scoring="roc_auc",
            max_iter=2000,
            random_state=seed,
            n_jobs=-1,
        )

    @staticmethod
    def elasticnet(
        l1_ratios: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
        cv: int = 5,
        seed: int = 0,
    ) -> LogisticRegressionCV:
        return LogisticRegressionCV(
            penalty="elasticnet",
            solver="saga",
            l1_ratios=list(l1_ratios),
            cv=cv,
            scoring="roc_auc",
            max_iter=5000,
            random_state=seed,
            n_jobs=-1,
        )

    @staticmethod
    def all(seed: int = 0) -> dict[str, LogisticRegression | LogisticRegressionCV]:
        return {
            "unregularized": BaselineModels.unregularized(seed),
            "lasso": BaselineModels.lasso(seed=seed),
            "ridge": BaselineModels.ridge(seed=seed),
            "elasticnet": BaselineModels.elasticnet(seed=seed),
        }


def count_retained_features(estimator: LogisticRegression | LogisticRegressionCV) -> int:
    """Nonzero-coefficient count. Meaningful for L1 and elastic-net only."""
    coefs = np.asarray(estimator.coef_).ravel()
    return int(np.sum(np.abs(coefs) > 1e-10))
