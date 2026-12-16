"""Run a reproducible Optuna search on the training data."""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy
from churn.tracking import tracker


def main():
    import optuna

    mlflow = tracker()
    mlflow.set_experiment("churn-tuning")
    params = load_params()
    features, labels = split_xy(pd.read_csv(Path(params["data"]["processed_dir"]) / "train.csv"))
    seed = params["seed"]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    def objective(trial):
        settings = {
            "n_estimators": trial.suggest_int("n_estimators", 75, 200, step=25),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 12),
        }
        model = build_pipeline({"model": "random_forest", "random_forest": settings}, seed)
        with mlflow.start_run(nested=True, run_name=f"trial-{trial.number}"):
            mlflow.log_params(settings)
            score = float(
                cross_val_score(model, features, labels, cv=folds, scoring="roc_auc").mean()
            )
            mlflow.log_metric("cv_roc_auc", score)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    with mlflow.start_run(run_name="random-forest-search"):
        study.optimize(objective, n_trials=20)
        result = {"random_forest": study.best_params, "cv_roc_auc": study.best_value}
        report = Path("reports/best_params.yaml")
        report.parent.mkdir(exist_ok=True)
        report.write_text(yaml.safe_dump(result), encoding="utf-8")
        mlflow.log_artifact(str(report))
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
