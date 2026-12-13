.PHONY: install fetch build train test api web serve clean

install:      ## Create venv and install the package with dev extras
	python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -e ".[dev]"

fetch:        ## Download and cache raw data snapshots (network required)
	.venv/bin/python -m sports_predictors.cli fetch

build:        ## Build leakage-safe feature tables + Elo ratings
	.venv/bin/python -m sports_predictors.cli build

train:        ## Train models, evaluate, and export artifacts for the web app
	.venv/bin/python -m sports_predictors.cli train

pipeline:     ## fetch -> build -> train
	.venv/bin/python -m sports_predictors.cli all

test:         ## Run the test suite
	.venv/bin/python -m pytest -q

api:          ## Serve the prediction API on :8000
	.venv/bin/uvicorn sports_predictors.api.app:app --reload --port 8000

web:          ## Serve the static web app on :5173
	.venv/bin/python -m http.server 5173 --directory web

clean:        ## Remove generated artifacts
	rm -rf artifacts/models/*.joblib artifacts/metrics/*.json artifacts/plots/*.html data/snapshots/*.csv
