.PHONY: help setup fetch substrates skeleton labels check lint format typecheck clean

# Optional stacks to install with `make setup`, e.g. EXTRAS="--extra plm --extra chem"
EXTRAS ?=

help:             ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-11s %s\n", $$1, $$2}'

setup:            ## install the locked Python env and pre-commit hooks
	uv sync --locked $(EXTRAS)
	uv run pre-commit install

fetch:            ## download every open dataset in configs/datasets.toml and verify checksums
	uv run bitterload data fetch

substrates:       ## build pea, soy and lupin mature chains from UniProt into data/processed/substrates/
	uv run bitterload substrate build pea soy lupin

skeleton:         ## exploratory Phase 1 run: corpus treatments to baselines, scored on the development study
	uv run bitterload skeleton

labels:           ## build the Phase 2 label table, modelling table and held-out splits
	uv run bitterload labels build

check:            ## validate configs, curated tables and the prediction lock (offline)
	uv run bitterload check

lint:             ## ruff check and format check
	uv run ruff check .
	uv run ruff format --check .

format:           ## apply ruff fixes and formatting
	uv run ruff check --fix .
	uv run ruff format .

typecheck:        ## mypy over src/
	uv run mypy

clean:            ## remove fetched and derived data (curated tables and results stay)
	rm -rf data/raw/* data/interim/* data/processed/*
	touch data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep
