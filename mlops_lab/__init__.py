"""Shared code for the MLOps lab."""

import os

# Stop MLflow from sending usage statistics over the internet.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
