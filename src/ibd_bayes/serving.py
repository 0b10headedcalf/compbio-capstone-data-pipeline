"""Serving-side types shared by the trainer script and the Streamlit app.

Pickle resolves classes by their fully-qualified import path. Keeping the
Artifact container here (not in `scripts/`) makes the .pkl portable between
the trainer, the app, and any future CLI serving entrypoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ibd_bayes.models.horseshoe import HorseshoeLogistic
from ibd_bayes.models.polynomial_stage import PolynomialStage


@dataclass
class Artifact:
    """Self-describing bundle for serving the two-stage classifier."""

    stage1: HorseshoeLogistic
    stage2: PolynomialStage | None
    retained_idx: np.ndarray
    n_taxa: int
    pip_kind: str
    pip_alpha: float
