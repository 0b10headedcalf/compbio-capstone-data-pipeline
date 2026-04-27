# IBD-Bayesian

Two-stage Bayesian pipeline. **Horseshoe shrinkage → polynomial logistic regression** for IBD diagnosis from high-dimensional metagenomic data.

## Quickstart

```bash
make install    # sync deps via uv
make repro      # simulate synthetic cohort + run CV benchmark
make train      # train serving artifact for streamlit
make app        # launch streamlit demo
```

## Flow

1. `ibd-bayes run` (via `make repro`) — simulate synthetic counts → CLR → horseshoe stage 1 → PIP feature selection → polynomial stage 2 → benchmark vs baselines. Writes `results/`.
2. `scripts/train_artifact.py` (via `make train`) — train full two-stage model on synthetic cohort, pickle to `artifacts/model.pkl`.
3. `app/streamlit_app.py` (via `make app`) — load artifact, predict on uploaded CSV or synthetic probe.

## Layout

```
src/ibd_bayes/
  preprocessing/compositional.py   # CLR
  data/simulate.py                 # synthetic cohort generator
  models/                          # horseshoe, polynomial stage, baselines
  inference/                       # PIP selection, MCMC diagnostics
  metrics/classification.py        # AUC, sens@spec
  pipeline/run.py                  # CV benchmark runner
  cli.py                           # typer CLI
configs/experiment.yaml            # pipeline config
scripts/train_artifact.py          # train serving artifact
app/streamlit_app.py               # demo UI
docs/                              # design notes + walkthrough
```

## License

MIT.
