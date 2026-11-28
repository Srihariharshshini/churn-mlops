"""Prepare customer features and build the churn model pipeline."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "churn"
ID_COLUMN = "customer_id"

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
CATEGORICAL_FEATURES = ["contract", "payment_method", "internet_service"]
BINARY_FEATURES = ["is_senior"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Fill missing totals and calculate two extra customer features."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> RatioFeatures:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        estimate = X["tenure_months"] * X["monthly_charges"]
        X["total_charges"] = X["total_charges"].astype(float).fillna(estimate)

        # Treat zero months as one for division to avoid dividing by zero.
        tenure = X["tenure_months"].clip(lower=1)
        X["avg_monthly_spend"] = X["total_charges"] / tenure
        X["calls_per_year"] = X["support_calls"] / (tenure / 12.0)
        return X


def build_preprocessor() -> ColumnTransformer:
    numeric = NUMERIC_FEATURES + ["avg_monthly_spend", "calls_per_year"]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ]
    )


def build_model(train_params: dict[str, Any], seed: int) -> BaseEstimator:
    name = train_params["model"]
    settings = train_params.get(name, {})

    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=seed, **settings)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **settings)

    raise ValueError(f"unknown model: {name!r}")


def build_pipeline(train_params: dict[str, Any], seed: int) -> Pipeline:
    return Pipeline(
        [
            ("ratios", RatioFeatures()),
            ("preprocess", build_preprocessor()),
            ("model", build_model(train_params, seed)),
        ]
    )


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model inputs X and the correct answers y."""
    return df[FEATURES], df[TARGET]
