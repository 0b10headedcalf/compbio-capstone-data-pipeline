"""Streamlit demo — upload taxa counts, get IBD probability + uncertainty.

Run: `uv run streamlit run app/streamlit_app.py`
Model artifact required: `artifacts/model.pkl` (produce via
`uv run python scripts/train_artifact.py`).
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ibd_bayes.data.simulate import SimulationParams, simulate_metagenomic_counts
from ibd_bayes.preprocessing.compositional import add_pseudocount, clr_transform

ARTIFACT_PATH = Path("artifacts/model.pkl")


@st.cache_resource(show_spinner="Loading pretrained model…")
def load_artifact() -> object:
    if not ARTIFACT_PATH.exists():
        st.error(
            f"No model artifact at `{ARTIFACT_PATH}`. "
            "Run `uv run python scripts/train_artifact.py` first."
        )
        st.stop()
    with ARTIFACT_PATH.open("rb") as f:
        return pickle.load(f)


def parse_uploaded(file: io.BytesIO, expected_p: int) -> np.ndarray | None:
    try:
        df = pd.read_csv(file)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read CSV: {e}")
        return None
    if df.shape[1] != expected_p:
        st.error(
            f"Expected {expected_p} taxa columns, got {df.shape[1]}. "
            "Upload must have rows=samples, cols=taxa in training order."
        )
        return None
    if (df.values < 0).any():
        st.error("Counts must be non-negative.")
        return None
    return df.values.astype(np.float64)


def synthetic_example(n: int, p: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Draw a small probe cohort from the same generative process."""
    cohort = simulate_metagenomic_counts(
        SimulationParams(n_samples=n, n_taxa=p, n_signal=15, seed=seed)
    )
    return cohort.counts.astype(np.float64), cohort.labels


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="IBD Bayesian Classifier", layout="wide")
st.title("IBD Bayesian Classifier — horseshoe + polynomial")
st.caption(
    "Two-stage Bayesian pipeline (horseshoe shrinkage → polynomial logistic) "
    "for high-dimensional metagenomic data. Outputs calibrated probabilities "
    "with credible intervals."
)

artifact = load_artifact()
stage1 = artifact.stage1
stage2 = artifact.stage2
retained = artifact.retained_idx
expected_p = artifact.n_taxa

with st.sidebar:
    st.header("Input")
    mode = st.radio(
        "Data source",
        ["Upload CSV", "Synthetic example"],
        help="CSV must have rows=samples, cols=taxa (same order as training).",
    )
    if mode == "Upload CSV":
        uploaded = st.file_uploader("Taxa counts CSV", type=["csv"])
        counts = parse_uploaded(uploaded, expected_p) if uploaded is not None else None
    else:
        n_probe = st.slider("n samples", 5, 50, 20)
        seed = st.slider("seed", 0, 50, 0)
        counts, true_labels = synthetic_example(n_probe, expected_p, seed=seed)
        st.caption(f"Generated {n_probe} samples, {expected_p} taxa.")

    st.divider()
    st.markdown("**Pipeline**")
    st.markdown(
        f"- Training cohort: *synthetic, n=300 p={expected_p}*\n"
        f"- Retained taxa (FDR 0.1): **{len(retained)}**\n"
        f"- Stage-2 active: {'yes' if stage2 is not None else 'no'}"
    )

if counts is None:
    st.info("Upload a CSV or pick the synthetic example to run inference.")
    st.stop()

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

with st.spinner("Running inference…"):
    X = clr_transform(add_pseudocount(counts))
    if stage2 is not None and len(retained) >= 2:
        probs_samples = stage2.predict_proba_samples(X[:, retained])
    else:
        probs_samples = stage1.predict_proba_samples(X)

    mean = probs_samples.mean(axis=1)
    lo = np.quantile(probs_samples, 0.025, axis=1)
    hi = np.quantile(probs_samples, 0.975, axis=1)

st.subheader("Predictions")
results = pd.DataFrame(
    {
        "sample": np.arange(len(mean)),
        "P(IBD)": mean,
        "95% HDI low": lo,
        "95% HDI high": hi,
    }
)
if mode == "Synthetic example":
    results.insert(1, "true label", true_labels)

col1, col2 = st.columns([3, 2])
with col1:
    st.dataframe(
        results.style.format(
            {"P(IBD)": "{:.3f}", "95% HDI low": "{:.3f}", "95% HDI high": "{:.3f}"}
        ),
        height=420,
        use_container_width=True,
    )
with col2:
    chart_df = results.set_index("sample")[["P(IBD)"]]
    st.bar_chart(chart_df, height=420, use_container_width=True)

# ---------------------------------------------------------------------------
# Top PIP taxa (stage 1 interpretability)
# ---------------------------------------------------------------------------

st.subheader("Top taxa by posterior inclusion probability")
pips = stage1.posterior_inclusion_probabilities()
top_k = st.slider("Top-k to show", 5, 40, 20)
order = np.argsort(-pips)[:top_k]
pip_df = pd.DataFrame(
    {"taxon": [f"taxon_{i}" for i in order], "PIP": pips[order]}
).set_index("taxon")
st.bar_chart(pip_df, height=380, use_container_width=True)

st.caption(
    "PIP = P(|β| > 0.1 | data) under the horseshoe prior. FDR-controlled "
    "selection retains taxa at Bayesian FDR ≤ 0.1."
)
