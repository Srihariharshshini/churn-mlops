.DEFAULT_GOAL := help

help: ## List the available commands
	@echo "Targets: install, data, train, pipeline"

install: ## Create the virtual environment
	uv sync --extra train
	uv run --extra train pre-commit install

data: ## Generate the raw dataset
	uv run python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv

train: ## Prepare the data and train the model
	uv run python -m churn.prepare
	uv run python -m churn.train
	uv run python -m churn.evaluate

.PHONY: help install data train

lint: ## Check style and common bugs
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix style automatically
	uv run ruff check --fix .
	uv run ruff format .

test: ## Run the test suite
	uv run pytest

.PHONY: lint format test

pipeline: ## Prepare, train, and evaluate through DVC
	uv run --extra train dvc repro
	uv run --extra train dvc metrics show

.PHONY: pipeline
