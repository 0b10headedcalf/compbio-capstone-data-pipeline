.PHONY: help install repro train app clean

help:
	@echo "ibd-bayes — pipeline tasks"
	@echo "  install  sync deps via uv"
	@echo "  repro    simulate + run benchmark pipeline"
	@echo "  train    train artifact for streamlit (artifacts/model.pkl)"
	@echo "  app      launch streamlit demo"
	@echo "  clean    remove caches and outputs"

install:
	uv sync

repro:
	uv run ibd-bayes run --config configs/experiment.yaml --seed 42

train:
	uv run python scripts/train_artifact.py

app:
	uv run streamlit run app/streamlit_app.py

clean:
	rm -rf results artifacts data/interim build dist *.egg-info
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +
