"""Register, compare, and export churn models in the local MLflow registry."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churn.features import split_xy
from churn.prepare import RAW_SCHEMA, clean
from churn.tracking import tracker

NAME = "churn-classifier"


def compare(champion, challenger, frame):
    features, labels = split_xy(frame)
    y = labels.to_numpy(dtype=int)
    old = champion.predict_proba(features)[:, list(champion.classes_).index(1)]
    new = challenger.predict_proba(features)[:, list(challenger.classes_).index(1)]
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(1000):
        draw = np.r_[
            rng.choice(positive, len(positive), replace=True),
            rng.choice(negative, len(negative), replace=True),
        ]
        differences.append(roc_auc_score(y[draw], new[draw]) - roc_auc_score(y[draw], old[draw]))
    lower, upper = np.quantile(differences, [0.025, 0.975])
    old_auc = float(roc_auc_score(y, old))
    new_auc = float(roc_auc_score(y, new))
    return {
        "rows": len(frame),
        "champion_roc_auc": old_auc,
        "challenger_roc_auc": new_auc,
        "auc_difference": new_auc - old_auc,
        "bootstrap_interval": [float(lower), float(upper)],
        "promote": bool(lower > 0 and new_auc >= 0.75),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register")
    register.add_argument("alias", choices=("champion", "challenger"))
    register.add_argument("--metadata", type=Path, default=Path("models/metadata.json"))
    promote = sub.add_parser("promote")
    promote.add_argument("--current", type=Path, required=True)
    alias = sub.add_parser("set-champion")
    alias.add_argument("version")
    sub.add_parser("export")
    args = parser.parse_args()
    mlflow = tracker()
    import mlflow.sklearn as sklearn

    client = mlflow.MlflowClient()
    if args.action == "register":
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        version = mlflow.register_model(metadata["model_uri"], NAME)
        client.set_registered_model_alias(NAME, args.alias, version.version)
        print(f"{NAME}@{args.alias} = {version.version}")
    elif args.action == "promote":
        old = client.get_model_version_by_alias(NAME, "champion")
        new = client.get_model_version_by_alias(NAME, "challenger")
        frame = RAW_SCHEMA.validate(clean(pd.read_csv(args.current)), lazy=True)
        result = compare(
            sklearn.load_model(f"models:/{NAME}/{old.version}"),
            sklearn.load_model(f"models:/{NAME}/{new.version}"),
            frame,
        )
        result.update(champion_version=old.version, challenger_version=new.version)
        report = Path("reports/registry_promotion.json")
        report.parent.mkdir(exist_ok=True)
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if result["promote"]:
            client.set_registered_model_alias(NAME, "champion", new.version)
        print(json.dumps(result, indent=2))
    elif args.action == "set-champion":
        client.set_registered_model_alias(NAME, "champion", args.version)
    else:
        version = client.get_model_version_by_alias(NAME, "champion")
        folder = Path("models/champion")
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            sklearn.load_model(f"models:/{NAME}/{version.version}"), folder / "model.joblib"
        )
        metadata = {"version": version.version, "run_id": version.run_id}
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(metadata)


if __name__ == "__main__":
    main()
