"""Compare a production window to training inputs and evaluate labelled predictions."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from churn.evaluate import compute_metrics
from churn.features import FEATURES, NUMERIC_FEATURES, build_pipeline
from churn.prepare import clean
from churn.schema import RAW_SCHEMA, SCORING_SCHEMA


def population_stability(reference: pd.Series, current: pd.Series) -> float:
    counts = pd.concat([reference.value_counts(), current.value_counts()], axis=1).fillna(0)
    shares = counts.to_numpy(dtype=float) + 0.5
    shares /= shares.sum(axis=0)
    old, new = shares.T
    return float(np.sum((new - old) * np.log(new / old)))


def feature_drift(reference, current):
    report = {}
    for name in FEATURES:
        old, new = reference[name], current[name]
        if name in NUMERIC_FEATURES:
            a = old.dropna().to_numpy(dtype=float)
            b = new.dropna().to_numpy(dtype=float)
            if not len(a) or not len(b):
                report[name] = {"missing_reference": not len(a), "missing_current": not len(b)}
                continue
            edges = np.r_[-np.inf, np.unique(np.quantile(a, np.arange(1, 10) / 10)), np.inf]
            old_bins = pd.cut(old, edges).astype("string").fillna("<missing>")
            new_bins = pd.cut(new, edges).astype("string").fillna("<missing>")
            report[name] = {
                "psi": population_stability(old_bins, new_bins),
                "ks_p_value": float(ks_2samp(a, b).pvalue),
                "wasserstein": float(wasserstein_distance(a, b)),
            }
        else:
            old = old.astype("string").fillna("<missing>")
            new = new.astype("string").fillna("<missing>")
            counts = pd.concat([old.value_counts(), new.value_counts()], axis=1).fillna(0)
            report[name] = {
                "psi": population_stability(old, new),
                "chi_square_p_value": float(
                    chi2_contingency(counts.T.to_numpy(dtype=float), correction=False).pvalue
                ),
            }
    return report


def domain_auc(reference, current):
    frame = pd.concat([reference[FEATURES], current[FEATURES]], ignore_index=True)
    labels = np.r_[np.zeros(len(reference)), np.ones(len(current))]
    fit_x, test_x, fit_y, test_y = train_test_split(
        frame, labels, test_size=0.3, random_state=42, stratify=labels
    )
    model = build_pipeline(
        {"model": "random_forest", "random_forest": {"n_estimators": 100, "max_depth": 6}}, 42
    )
    model.fit(fit_x, fit_y)
    return float(roc_auc_score(test_y, model.predict_proba(test_x)[:, 1]))


def report_window(reference, current, model, *, estimate=False):
    labelled = "churn" in current
    current = (RAW_SCHEMA if labelled else SCORING_SCHEMA).validate(clean(current), lazy=True)
    report = {
        "rows": len(current),
        "features": feature_drift(reference, current),
        "domain_roc_auc": domain_auc(reference, current),
    }
    scores = model.predict_proba(current[FEATURES])[:, list(model.classes_).index(1)]
    flagged = scores >= 0.5
    if estimate:
        report["estimated_without_labels"] = {
            "precision": float(scores[flagged].mean()) if flagged.any() else None,
            "recall": float(scores[flagged].sum() / scores.sum()) if scores.sum() else None,
            "churn_rate": float(scores.mean()),
        }
    if labelled:
        report["performance"] = {
            "metrics": compute_metrics(model, current),
            "actual_churn_rate": float(current["churn"].mean()),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()
    report = report_window(
        pd.read_csv(args.reference),
        pd.read_csv(args.current),
        joblib.load(args.model),
        estimate=args.estimate,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
