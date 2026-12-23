"""Prediction API (MLOps stage: serving).

An API lets other programs use the models by sending web requests.
Start it with: uvicorn api.main:app --reload
Then open http://localhost:8000/docs to try it in the browser.
"""

from functools import lru_cache
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mlops_lab.config import MODELS_DIR, TASKS
from mlops_lab.general import check_row, model_file, predict_table
from mlops_lab.predict import predict
from mlops_lab.schemas import CancerInput, CustomerInput, HouseInput, readable_errors

app = FastAPI(title="MLOps Lab API", version="2.0.0")


@app.exception_handler(RequestValidationError)
def invalid_input(request: Request, error: RequestValidationError):
    """Return status 422 with a short reason for each wrong field."""
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid input", "details": readable_errors(error.errors())},
    )


@app.exception_handler(FileNotFoundError)
def missing_model(request: Request, error: FileNotFoundError):
    """Explain the fix when nobody has trained the models yet."""
    return JSONResponse(
        status_code=503,
        content={"error": "Model not found. Run: python -m mlops_lab.train_all"},
    )


@app.get("/health")
def health():
    """Report whether the service is ready. Docker and Render call this."""
    models = {task: (MODELS_DIR / f"{task}.joblib").exists() for task in TASKS}
    ready = all(models.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ok" if ready else "models missing", "models": models},
    )


@app.post("/predict/regression")
def predict_regression(data: HouseInput):
    """Predict the median house price of a district."""
    return predict("regression", data.model_dump())


@app.post("/predict/classification")
def predict_classification(data: CancerInput):
    """Predict benign or malignant. For education only, not for medical use."""
    return predict("classification", data.model_dump())


@app.post("/predict/clustering")
def predict_clustering(data: CustomerInput):
    """Find the segment a customer belongs to."""
    return predict("clustering", data.model_dump())


# ---------- Models trained on your own data ----------

Task = Literal["regression", "classification", "clustering"]


@lru_cache
def load_custom(task):
    """Load a model saved by train_custom.py or downloaded from the web app.

    Only load .joblib files you trust: opening one can run code inside it.
    """
    return joblib.load(model_file(task))


def no_custom_model(task):
    """Explain how to add a model."""
    message = f"No custom {task} model. Run: python -m mlops_lab.train_custom {task} YOUR_FILE"
    return JSONResponse(status_code=404, content={"error": message})


@app.get("/custom/{task}")
def custom_info(task: Task):
    """Show which inputs your own model expects."""
    if not model_file(task).exists():
        return no_custom_model(task)
    info = load_custom(task)["info"]
    return {key: info[key] for key in ("selected_model", "target", "rows", "features")}


@app.post("/predict/custom/{task}")
def predict_custom(task: Task, row: dict[str, Any]):
    """Predict with your own model. Send one value per input column."""
    if not model_file(task).exists():
        return no_custom_model(task)
    bundle = load_custom(task)
    errors, warnings = check_row(bundle["info"], row)
    if errors:
        return JSONResponse(status_code=422, content={"error": "Invalid input", "details": errors})
    result = predict_table(bundle, pd.DataFrame([row])).iloc[0].to_dict()
    return {**result, "warnings": warnings}
