"""Log pipeline training and evaluation to the same local MLflow run."""

import hashlib
import json
import os
from pathlib import Path

RUN_FILE = Path("models/metadata.json")


def tracker():
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("CHURN_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("churn")
    return mlflow


def log_training(model_path, model, frame, params, cv_auc):
    if os.environ.get("CHURN_TRACK_EXPERIMENTS") != "1":
        return
    mlflow = tracker()
    with mlflow.start_run() as run:
        mlflow.log_params({"seed": params["seed"], "model": params["train"]["model"]})
        mlflow.log_params(params["train"][params["train"]["model"]])
        mlflow.log_metric("cv_roc_auc", cv_auc)
        mlflow.log_input(mlflow.data.from_pandas(frame, targets="churn"), context="training")
        import mlflow.sklearn as sklearn

        logged = sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["churn.features.RatioFeatures", "sklearn.tree._tree.Tree"],
        )
    RUN_FILE.write_text(
        json.dumps(
            {
                "run_id": run.info.run_id,
                "model_uri": logged.model_uri,
                "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def log_evaluation(model_path, test, metrics):
    if os.environ.get("CHURN_TRACK_EXPERIMENTS") != "1":
        return
    if not RUN_FILE.exists():
        raise SystemExit("Training metadata missing. Run the tracked train stage first.")
    metadata = json.loads(RUN_FILE.read_text(encoding="utf-8"))
    if metadata["sha256"] != hashlib.sha256(model_path.read_bytes()).hexdigest():
        raise SystemExit("The saved model does not match the recorded MLflow run.")
    mlflow = tracker()
    with mlflow.start_run(run_id=metadata["run_id"]):
        mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
        mlflow.log_input(mlflow.data.from_pandas(test, targets="churn"), context="evaluation")
