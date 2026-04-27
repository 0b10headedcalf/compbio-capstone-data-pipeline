"""End-to-end benchmark runner.

Wires together: CLR → (optional batch adjust) → horseshoe stage 1 → PIP
selection → polynomial stage 2 → baselines. Emits a benchmark table and
plots required by the Snakefile's `rule all`:
    - results/benchmark_table.csv
    - results/roc_curves.png
    - results/pip_top_taxa.png
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from ibd_bayes.inference.diagnostics import assert_converged  # noqa: E402
from ibd_bayes.inference.pip_selection import select_features_by_pip  # noqa: E402
from ibd_bayes.metrics.classification import (  # noqa: E402
    auc_score,
    sensitivity_at_specificity,
)
from ibd_bayes.models.baselines import (  # noqa: E402
    BaselineModels,
    count_retained_features,
)
from ibd_bayes.models.horseshoe import (  # noqa: E402
    HorseshoeConfig,
    HorseshoeLogistic,
    configure_numpyro,
)
from ibd_bayes.models.polynomial_stage import (  # noqa: E402
    PolynomialStage,
    PolynomialStageConfig,
)
from ibd_bayes.preprocessing.compositional import add_pseudocount, clr_transform  # noqa: E402


@dataclass
class BenchmarkResult:
    rows: list[dict[str, float | int | str]]
    # Cross-fold concatenated test-set scores per model, for ROC plot.
    concat_scores: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    # Mean PIP per feature, averaged across folds, for bar plot.
    mean_pips: np.ndarray | None = None
    # Per-fold MCMC diagnostics for the horseshoe stage.
    diagnostics: list[dict] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def load_experiment_config(path: Path) -> dict:
    with path.open() as f:
        cfg = yaml.safe_load(f)
    return cfg


def _clr_pipeline(X: NDArray[np.float64]) -> NDArray[np.float64]:
    return clr_transform(add_pseudocount(X))


def _plot_roc(
    concat: dict[str, tuple[np.ndarray, np.ndarray]], out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, (y_true, y_score) in concat.items():
        if len(y_true) == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("1 - specificity (FPR)")
    ax.set_ylabel("sensitivity (TPR)")
    ax.set_title("Cross-fold ROC curves")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_top_pips(mean_pips: np.ndarray, out_path: Path, k: int = 20) -> None:
    order = np.argsort(-mean_pips)[:k]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(range(len(order)), mean_pips[order][::-1])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"taxon_{i}" for i in order[::-1]], fontsize=8)
    ax.set_xlabel("mean PIP (across folds)")
    ax.set_title(f"Top-{k} taxa by posterior inclusion probability")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_benchmark(
    counts: NDArray[np.float64],
    labels: NDArray[np.int64],
    config: dict,
    out_dir: Path,
    seed: int = 42,
) -> BenchmarkResult:
    """Cross-validated benchmark over baselines + two-stage Bayesian pipeline."""
    configure_numpyro(num_chains=config["horseshoe"]["num_chains"])
    out_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=config["cv"]["n_splits"], shuffle=True, random_state=seed)
    rows: list[dict[str, float | int | str]] = []
    concat: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    pip_accum: list[np.ndarray] = []
    diag_rows: list[dict] = []
    diag_cfg = config.get("diagnostics", {})
    diag_strict = bool(diag_cfg.get("strict", False))
    diag_rhat = float(diag_cfg.get("rhat_threshold", 1.01))
    diag_ess = float(diag_cfg.get("ess_threshold", 100.0))

    def _stash(model_name: str, y_true: np.ndarray, y_score: np.ndarray) -> None:
        ys, ss = concat.setdefault(model_name, ([], []))
        ys.append(np.asarray(y_true))
        ss.append(np.asarray(y_score))

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(counts, labels)):
        X_train_raw, X_test_raw = counts[train_idx], counts[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        X_train = _clr_pipeline(X_train_raw)
        X_test = _clr_pipeline(X_test_raw)

        for name, model in BaselineModels.all(seed=seed).items():
            model.fit(X_train, y_train)
            scores = model.predict_proba(X_test)[:, 1]
            rows.append(
                {
                    "fold": fold_idx,
                    "model": name,
                    "auc": auc_score(y_test, scores),
                    "sens_at_90spec": sensitivity_at_specificity(y_test, scores, 0.9),
                    "retained": count_retained_features(model),
                }
            )
            _stash(name, y_test, scores)

        hs_cfg = HorseshoeConfig(**config["horseshoe"])
        hs = HorseshoeLogistic(hs_cfg).fit(X_train, y_train)
        diag = hs.diagnostics(rhat_threshold=diag_rhat, ess_threshold=diag_ess)
        report = assert_converged(diag, strict=diag_strict)
        diag_rows.append({"fold": fold_idx, **diag})
        print(f"fold {fold_idx}: {report.format()}")
        hs_scores = hs.predict_proba(X_test)
        pips = hs.posterior_inclusion_probabilities()
        pip_accum.append(pips)

        retained_idx = select_features_by_pip(
            pips,
            kind=config["pip"].get("kind", "fdr"),
            alpha=config["pip"].get("alpha", 0.1),
        )
        rows.append(
            {
                "fold": fold_idx,
                "model": "horseshoe",
                "auc": auc_score(y_test, hs_scores),
                "sens_at_90spec": sensitivity_at_specificity(y_test, hs_scores, 0.9),
                "retained": int(len(retained_idx)),
            }
        )
        _stash("horseshoe", y_test, hs_scores)

        if len(retained_idx) >= 2:
            poly_cfg = PolynomialStageConfig(**config["polynomial"])
            poly = PolynomialStage(poly_cfg).fit(X_train[:, retained_idx], y_train)
            poly_scores = poly.predict_proba(X_test[:, retained_idx])
            rows.append(
                {
                    "fold": fold_idx,
                    "model": "horseshoe+poly",
                    "auc": auc_score(y_test, poly_scores),
                    "sens_at_90spec": sensitivity_at_specificity(y_test, poly_scores, 0.9),
                    "retained": int(len(retained_idx)),
                }
            )
            _stash("horseshoe+poly", y_test, poly_scores)

    concat_arr = {
        name: (np.concatenate(ys), np.concatenate(ss)) for name, (ys, ss) in concat.items()
    }
    mean_pips = np.mean(np.stack(pip_accum), axis=0) if pip_accum else None

    result = BenchmarkResult(
        rows=rows,
        concat_scores=concat_arr,
        mean_pips=mean_pips,
        diagnostics=diag_rows,
    )
    result.to_dataframe().to_csv(out_dir / "benchmark_table.csv", index=False)
    if diag_rows:
        pd.DataFrame(diag_rows).to_csv(out_dir / "mcmc_diagnostics.csv", index=False)
    _plot_roc(concat_arr, out_dir / "roc_curves.png")
    if mean_pips is not None:
        _plot_top_pips(mean_pips, out_dir / "pip_top_taxa.png")
    return result
