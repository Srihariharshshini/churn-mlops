.DEFAULT_GOAL := help

help: ## List the available commands
	@echo "Targets: install, data, train"

install: ## Create the virtual environment
	uv sync

data: ## Generate the raw dataset
	uv run python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv

train: ## Prepare the data and train the model
	uv run python -m churn.prepare
	uv run python -m churn.train

.PHONY: help install data train
