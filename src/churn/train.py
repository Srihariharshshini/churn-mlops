"""Train and save the churn pipeline."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy
from churn.tracking import log_training


def main() -> None:
    params = load_params()
    processed = Path(params["data"]["processed_dir"])
    frame = pd.read_csv(processed / "train.csv")
    features, labels = split_xy(frame)

    model = build_pipeline(params["train"], params["seed"])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=params["seed"])
    cv_scores = cross_val_score(model, features, labels, cv=folds, scoring="roc_auc")
    model.fit(features, labels)

    model_path = Path("models/model.joblib")
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path)
    log_training(model_path, model, frame, params, float(cv_scores.mean()))
    print(f"train: cv_roc_auc={cv_scores.mean():.4f}")


if __name__ == "__main__":
    main()
