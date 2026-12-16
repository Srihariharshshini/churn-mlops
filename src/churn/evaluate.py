"""Evaluate the saved churn model on the held-out test set."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from churn.config import load_params
from churn.features import split_xy
from churn.tracking import log_evaluation


def compute_metrics(model: Any, test: pd.DataFrame, threshold: float = 0.5) -> dict[str, float]:
    features, labels = split_xy(test)
    positive_index = list(model.classes_).index(1)
    scores = model.predict_proba(features)[:, positive_index]
    predictions = scores >= threshold

    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "baseline_accuracy": float(1 - labels.mean()),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
    }


def main() -> None:
    params = load_params()
    settings = params["evaluate"]
    processed = Path(params["data"]["processed_dir"])
    test = pd.read_csv(processed / "test.csv")
    model_path = Path("models/model.joblib")
    model = joblib.load(model_path)

    metrics = compute_metrics(model, test, settings["threshold"])
    log_evaluation(model_path, test, metrics)
    score = metrics["roc_auc"]
    minimum = settings["min_roc_auc"]
    print(f"evaluate: roc_auc={score:.4f} accuracy={metrics['accuracy']:.4f}")
    if not score >= minimum:
        raise SystemExit(f"QUALITY GATE FAILED: roc_auc {score:.4f} < {minimum:.4f}")

    report = Path("reports/metrics.json")
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
