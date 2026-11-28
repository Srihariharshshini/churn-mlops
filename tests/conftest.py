"""Shared customer data and model fixtures."""

import joblib
import pandas as pd
import pytest

from churn.data import generate_customers
from churn.features import build_pipeline, split_xy

PARAMS = {
    "seed": 0,
    "train": {
        "model": "random_forest",
        "random_forest": {"n_estimators": 60, "max_depth": 6, "min_samples_leaf": 5},
    },
}


@pytest.fixture(scope="session")
def customers() -> pd.DataFrame:
    return generate_customers(3000, seed=1)


@pytest.fixture(scope="session")
def model(customers):
    X, y = split_xy(customers.iloc[:2000])
    return build_pipeline(PARAMS["train"], PARAMS["seed"]).fit(X, y)


@pytest.fixture(scope="session")
def model_file(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(model, path)
    (path.parent / "metadata.json").write_text('{"version": "test"}', encoding="utf-8")
    return path
