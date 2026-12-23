"""Let the web app get predictions from the API or from local models."""

import os

import requests
from pydantic import ValidationError

from mlops_lab.predict import predict
from mlops_lab.schemas import SCHEMAS, readable_errors


class PredictionError(Exception):
    """A problem that can be shown to the user as it is."""


def api_url():
    """Return the API address, or an empty string when none is set."""
    return os.getenv("API_URL", "").strip().rstrip("/")


def get_prediction(task, inputs):
    """Use the API when API_URL is set. Otherwise use the saved model directly."""
    if api_url():
        return predict_with_api(task, inputs)
    try:
        SCHEMAS[task](**inputs)
    except ValidationError as error:
        raise PredictionError(join_errors(readable_errors(error.errors()))) from error
    return predict(task, inputs)


def predict_with_api(task, inputs):
    """Send the inputs to the API and translate failures into clear messages."""
    try:
        # Free cloud servers sleep when idle and can take up to a minute to wake.
        response = requests.post(f"{api_url()}/predict/{task}", json=inputs, timeout=70)
    except requests.RequestException as error:
        raise PredictionError(f"Cannot reach the API at {api_url()}. Is it running?") from error
    if response.status_code == 422:
        raise PredictionError(join_errors(response.json()["details"]))
    if not response.ok:
        raise PredictionError(f"The API returned an error (status {response.status_code}).")
    return response.json()


def join_errors(details):
    """Put all field errors into one line."""
    return "; ".join(f"{item['field']}: {item['message']}" for item in details)
