"""Test data generation, validation, preparation, and quarantine."""

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from churn.data import generate_customers
from churn.features import FEATURES
from churn.prepare import clean, split
from churn.schema import RAW_SCHEMA, BatchError, check_batch, quarantine


def test_generator_is_deterministic():
    assert generate_customers(200, seed=3).equals(generate_customers(200, seed=3))


def test_cleaned_data_respects_the_contract(customers):
    RAW_SCHEMA.validate(clean(customers))


def test_raw_export_contains_duplicates_and_missing_totals(customers):
    assert customers["customer_id"].duplicated().any()
    missing_totals = customers["total_charges"].isna()
    assert missing_totals.any()
    assert (customers.loc[missing_totals, "tenure_months"] == 0).all()


def test_duplicated_ids_break_the_contract(customers):
    with pytest.raises(SchemaError):
        RAW_SCHEMA.validate(customers)


def test_churn_rate_is_realistic(customers):
    assert 0.15 < customers["churn"].mean() < 0.40


def test_drift_raises_prices():
    normal = generate_customers(2000, seed=5, drift=0.0)
    drifted = generate_customers(2000, seed=5, drift=1.0)
    assert drifted["monthly_charges"].mean() > normal["monthly_charges"].mean() + 10


@pytest.mark.parametrize(
    "column, bad_value",
    [("tenure_months", -1), ("contract", "weekly"), ("is_senior", 2), ("monthly_charges", -5.0)],
)
def test_schema_rejects_invalid_values(customers, column, bad_value):
    broken = clean(customers).head(10).copy()
    broken[column] = broken[column].astype(object)
    broken.loc[0, column] = bad_value

    with pytest.raises(SchemaError):
        RAW_SCHEMA.validate(broken)


def test_schema_rejects_inconsistent_total_charges(customers):
    broken = clean(customers).head(10).copy()
    broken.loc[0, "total_charges"] = broken.loc[0, "monthly_charges"] * 100 + 1000

    with pytest.raises(SchemaError):
        RAW_SCHEMA.validate(broken)


def test_schema_rejects_an_unexpected_column(customers):
    broken = clean(customers).head(10).assign(discount=10)

    with pytest.raises(SchemaErrors, match="discount"):
        RAW_SCHEMA.validate(broken, lazy=True)


def test_clean_removes_duplicate_customers(customers):
    unique = clean(customers).head(50)
    doubled = pd.concat([unique, unique.head(5)])
    assert len(clean(doubled)) == 50


def test_split_is_stratified(customers):
    train, test = split(clean(customers), test_size=0.2, seed=0)
    assert len(test) == 600
    assert abs(train["churn"].mean() - test["churn"].mean()) < 0.01
    assert set(train["customer_id"]).isdisjoint(test["customer_id"])


def test_quarantine_keeps_good_rows_and_explains_bad_ones(customers):
    batch = clean(customers).head(200)[["customer_id", *FEATURES]].copy()
    batch["contract"] = batch["contract"].astype(object)
    batch.loc[3, "contract"] = "weekly"
    batch.loc[7, "tenure_months"] = -1

    valid, invalid = quarantine(batch)

    assert len(valid) == 198
    assert sorted(invalid.index) == [3, 7]
    assert "contract" in invalid.loc[3, "reason"]
    assert "tenure_months" in invalid.loc[7, "reason"]


def test_a_missing_column_cannot_be_quarantined(customers):
    batch = clean(customers).head(50)[["customer_id", *FEATURES]].drop(columns="contract")

    with pytest.raises(SchemaErrors):
        quarantine(batch)


def test_batch_checks_reject_a_truncated_export(customers):
    check_batch(customers)

    with pytest.raises(BatchError, match="rows"):
        check_batch(customers.head(10))

    with pytest.raises(BatchError, match="too empty"):
        check_batch(customers.assign(support_calls=np.nan))
