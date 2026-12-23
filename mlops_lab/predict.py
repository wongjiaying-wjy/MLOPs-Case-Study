"""Load saved models and make predictions (MLOps stage: serving).

The API and the web app both use this file, so they always give the same answer.
"""

import json
from functools import lru_cache

import joblib
import pandas as pd

from mlops_lab.config import DISCLAIMER, MODELS_DIR, feature_names


@lru_cache
def load_model(task):
    """Load a model once and keep it in memory, because reading files is slow."""
    return joblib.load(MODELS_DIR / f"{task}.joblib")


@lru_cache
def load_metrics(task):
    """Read the scores that training saved next to the model."""
    return json.loads((MODELS_DIR / f"{task}_metrics.json").read_text(encoding="utf-8"))


def predict(task, inputs):
    """Predict for one record. Inputs must already be validated."""
    # Fix the column order: the model expects the order used in training.
    row = pd.DataFrame([inputs])[feature_names(task)]
    model = load_model(task)
    if task == "regression":
        return format_price(model, row)
    if task == "classification":
        return format_diagnosis(model, row)
    return format_segment(model, row)


def format_price(model, row):
    """Convert the model's unit ($100,000) to dollars."""
    return {"predicted_price_usd": round(float(model.predict(row)[0]) * 100_000)}


def format_diagnosis(model, row):
    """Return the class with its probability, so users can see the confidence."""
    probability = float(model.predict_proba(row)[0][1])
    return {
        "diagnosis": "malignant" if int(model.predict(row)[0]) == 1 else "benign",
        "probability_malignant": round(probability, 4),
        "disclaimer": DISCLAIMER,
    }


def format_segment(model, row):
    """Return the cluster number with its readable name."""
    cluster = int(model.predict(row)[0])
    return {"cluster": cluster, "segment": load_metrics("clustering")["clusters"][cluster]["name"]}
