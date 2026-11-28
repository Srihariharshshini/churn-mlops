# Customer Churn Prediction

This project trains a model to predict whether a customer will cancel their subscription. It generates simulated customer data, removes duplicates, and evaluates the model on a held-out test set.

## Run from the project folder

```powershell
uv sync
uv run python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv
uv run python -m churn.prepare
uv run python -m churn.train
```

The training command prints ROC AUC, accuracy, and baseline accuracy. It saves the trained pipeline to `models/model.joblib`.
