"""Save results: model files for deployment, MLflow for experiment history."""

import json
import os

import joblib
import mlflow

from mlops_lab.config import ROOT


def save_model(task, model, metrics, output_dir):
    """Write <task>.joblib and <task>_metrics.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # compress=3 makes the file small enough for GitHub.
    joblib.dump(model, output_dir / f"{task}.joblib", compress=3)
    text = json.dumps(metrics, indent=2)
    (output_dir / f"{task}_metrics.json").write_text(text + "\n", encoding="utf-8")


def log_run(task, run_name, params, metrics):
    """Record one experiment in MLflow so runs can be compared later."""
    default_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default_uri))
    mlflow.set_experiment(f"mlops-lab-{task}")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
