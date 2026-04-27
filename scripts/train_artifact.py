"""Train horseshoe+poly on a full synthetic cohort, pickle for Streamlit.

Usage:
    uv run python scripts/train_artifact.py
Output:
    artifacts/model.pkl
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from ibd_bayes.data.simulate import SimulationParams, simulate_metagenomic_counts
from ibd_bayes.inference.pip_selection import select_features_by_pip
from ibd_bayes.models.horseshoe import (
    HorseshoeConfig,
    HorseshoeLogistic,
    configure_numpyro,
)
from ibd_bayes.models.polynomial_stage import PolynomialStage, PolynomialStageConfig
from ibd_bayes.preprocessing.compositional import add_pseudocount, clr_transform
from ibd_bayes.serving import Artifact


def main() -> None:
    configure_numpyro(num_chains=1)

    sim = SimulationParams(
        n_samples=300,
        n_taxa=500,
        n_signal=15,
        interaction_pairs=3,
        effect_size=1.5,
        seed=42,
    )
    cohort = simulate_metagenomic_counts(sim)
    X = clr_transform(add_pseudocount(cohort.counts.astype(np.float64)))

    print(f"[train] n={sim.n_samples} p={sim.n_taxa} — stage 1 NUTS...")
    stage1 = HorseshoeLogistic(
        HorseshoeConfig(num_warmup=500, num_samples=500, num_chains=1, target_accept=0.95)
    ).fit(X, cohort.labels)

    pips = stage1.posterior_inclusion_probabilities()
    retained = select_features_by_pip(pips, kind="fdr", alpha=0.1)
    print(f"[train] retained {len(retained)} / {sim.n_taxa} taxa at FDR 0.1")

    stage2: PolynomialStage | None = None
    if len(retained) >= 2:
        print("[train] stage 2 polynomial + horseshoe...")
        stage2 = PolynomialStage(
            PolynomialStageConfig(
                degree=2,
                interactions=True,
                stage2_model="horseshoe",
                horseshoe=HorseshoeConfig(
                    num_warmup=500, num_samples=500, num_chains=1, target_accept=0.95
                ),
            )
        ).fit(X[:, retained], cohort.labels)

    artifact = Artifact(
        stage1=stage1,
        stage2=stage2,
        retained_idx=retained,
        n_taxa=sim.n_taxa,
        pip_kind="fdr",
        pip_alpha=0.1,
    )

    out = Path("artifacts/model.pkl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(artifact, f)
    print(f"[train] wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
