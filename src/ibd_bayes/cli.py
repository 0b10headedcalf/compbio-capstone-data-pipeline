"""Typer CLI: ``ibd-bayes [simulate|benchmark|run] ...``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import typer
from rich.console import Console

from ibd_bayes.data.simulate import SimulationParams, simulate_metagenomic_counts
from ibd_bayes.pipeline.run import load_experiment_config, run_benchmark

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Two-stage Bayesian pipeline for IBD diagnosis.",
)
console = Console()


@app.command()
def simulate(
    n_samples: int = 400,
    n_taxa: int = 1500,
    n_signal: int = 20,
    seed: int = 42,
    out_counts: Path = Path("data/interim/synthetic_counts.parquet"),
    out_labels: Path = Path("data/interim/synthetic_labels.parquet"),
) -> None:
    """Generate synthetic metagenomic cohort with known signal."""
    out_counts.parent.mkdir(parents=True, exist_ok=True)
    out_labels.parent.mkdir(parents=True, exist_ok=True)
    params = SimulationParams(
        n_samples=n_samples, n_taxa=n_taxa, n_signal=n_signal, seed=seed
    )
    cohort = simulate_metagenomic_counts(params)
    pd.DataFrame(cohort.counts).to_parquet(out_counts)
    pd.DataFrame({"label": cohort.labels}).to_parquet(out_labels)
    console.print(
        f"[green]simulated[/] n={n_samples} p={n_taxa} k={n_signal} → {out_counts}"
    )


@app.command()
def benchmark(
    counts: Path = typer.Option(..., exists=True, readable=True),
    labels: Path = typer.Option(..., exists=True, readable=True),
    config: Path = typer.Option(Path("configs/experiment.yaml"), exists=True),
    out_dir: Path = Path("results/"),
    seed: int = 42,
) -> None:
    """Run CV benchmark over baselines + horseshoe + polynomial."""
    counts_df = pd.read_parquet(counts)
    labels_df = pd.read_parquet(labels)
    cfg = load_experiment_config(config)
    result = run_benchmark(
        counts=counts_df.to_numpy(dtype=np.float64),
        labels=labels_df["label"].to_numpy(dtype=np.int64),
        config=cfg,
        out_dir=out_dir,
        seed=seed,
    )
    df = result.to_dataframe()
    console.print(df.groupby("model")[["auc", "sens_at_90spec", "retained"]].mean())


@app.command()
def run(
    config: Path = typer.Option(Path("configs/experiment.yaml"), exists=True),
    seed: int = 42,
    out_dir: Path = Path("results/"),
) -> None:
    """End-to-end: simulate → benchmark on synthetic cohort (repro target)."""
    cfg = load_experiment_config(config)
    sim_cfg = cfg["synthetic"]
    cohort = simulate_metagenomic_counts(SimulationParams(seed=seed, **sim_cfg))
    result = run_benchmark(
        counts=cohort.counts.astype(np.float64),
        labels=cohort.labels,
        config=cfg,
        out_dir=out_dir,
        seed=seed,
    )
    df = result.to_dataframe()
    console.print("[bold]per-model means:[/]")
    console.print(df.groupby("model")[["auc", "sens_at_90spec", "retained"]].mean())


if __name__ == "__main__":
    app()
