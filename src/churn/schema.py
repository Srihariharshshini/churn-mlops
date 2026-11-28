"""Validate customer data for training and scoring."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from churn.data import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "customer_id": pa.Column(str, unique=True),
        "tenure_months": pa.Column(int, pa.Check.in_range(0, 72)),
        "monthly_charges": pa.Column(float, pa.Check.in_range(0, 500)),
        "total_charges": pa.Column(float, pa.Check.ge(0), nullable=True),
        "contract": pa.Column(str, pa.Check.isin(CONTRACTS)),
        "payment_method": pa.Column(str, pa.Check.isin(PAYMENT_METHODS)),
        "internet_service": pa.Column(str, pa.Check.isin(INTERNET_SERVICES)),
        "support_calls": pa.Column(int, pa.Check.ge(0)),
        "is_senior": pa.Column(int, pa.Check.isin([0, 1])),
        "churn": pa.Column(int, pa.Check.isin([0, 1])),
    },
    checks=pa.Check(
        lambda df: (
            df["total_charges"].isna()
            | (
                df["total_charges"]
                <= df["tenure_months"] * df["monthly_charges"] * 1.10 + 1.0
            )
        ),
        error="total_charges inconsistent with tenure_months x monthly_charges",
    ),
    name="raw_customers",
    coerce=True,
    strict=True,
)

SCORING_SCHEMA = RAW_SCHEMA.remove_columns(["churn"]).set_name("scoring_customers")


class BatchError(ValueError):
    """The export as a whole is unusable."""


def check_batch(
    df: pd.DataFrame, min_rows: int = 100, max_missing: float = 0.05
) -> None:
    """Reject an export that is too small or has a mostly incomplete column."""
    if len(df) < min_rows:
        raise BatchError(f"only {len(df)} rows (minimum {min_rows}): incomplete export?")

    missing = df.drop(columns=["total_charges"], errors="ignore").isna().mean()
    too_empty = missing[missing > max_missing]
    if not too_empty.empty:
        raise BatchError(f"columns too empty: {too_empty.round(3).to_dict()}")


def quarantine(
    df: pd.DataFrame, schema: pa.DataFrameSchema = SCORING_SCHEMA
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return valid rows and a separate table of rejected rows with reasons."""
    try:
        return schema.validate(df, lazy=True), df.iloc[0:0].assign(reason="")
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        if cases["index"].isna().any():
            raise

        cases = cases.assign(index=cases["index"].astype(int))
        columns = cases["column"].where(cases["schema_context"] == "Column", "row")
        reasons = (
            cases.assign(what=columns.fillna("row") + ": " + cases["check"].astype(str))
            .groupby("index")["what"]
            .apply(lambda checks: "; ".join(sorted(set(checks))))
        )
        invalid = df.loc[reasons.index].assign(reason=reasons.to_numpy())
        valid = schema.validate(df.drop(index=reasons.index), lazy=True)
        return valid, invalid
