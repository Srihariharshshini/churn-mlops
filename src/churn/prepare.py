"""Remove duplicate customers and create the training and test datasets."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import load_params
from churn.config import load_params
from churn.schema import RAW_SCHEMA



def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per customer."""
    return df.drop_duplicates(subset="customer_id").reset_index(drop=True)


def split(
    df: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split customers while preserving the churn proportion in both groups."""
    return train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["churn"]
    )


def main() -> None:
    params = load_params()
    raw = pd.read_csv(params["data"]["raw_path"])
    df = RAW_SCHEMA.validate(clean(raw), lazy=True)
    train, test = split(df, params["data"]["test_size"], params["seed"])

    out = Path(params["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"prepare: {len(raw)} raw rows, train {len(train)}, test {len(test)}")


if __name__ == "__main__":
    main()
