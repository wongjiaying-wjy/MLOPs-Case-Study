"""Check the API with correct and incorrect requests."""

import pytest
from fastapi.testclient import TestClient

from api.main import app, load_custom
from mlops_lab import general
from mlops_lab import predict as predict_module
from mlops_lab.config import DATA_DIR
from mlops_lab.train_custom import train_file

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_regression(valid_inputs):
    response = client.post("/predict/regression", json=valid_inputs["regression"])
    assert response.status_code == 200
    assert 10_000 < response.json()["predicted_price_usd"] < 510_000


def test_classification(valid_inputs):
    response = client.post("/predict/classification", json=valid_inputs["classification"])
    body = response.json()
    assert response.status_code == 200
    assert body["diagnosis"] in {"benign", "malignant"}
    assert 0 <= body["probability_malignant"] <= 1
    assert "not for medical use" in body["disclaimer"]


def test_clustering():
    response = client.post("/predict/clustering", json={"annual_income": 100, "spending_score": 85})
    assert response.status_code == 200
    assert response.json()["segment"] == "High income, high spending"


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"annual_income": -5}, "annual_income"),  # out of range
        ({"annual_income": "abc"}, "annual_income"),  # wrong type
        ({"annual_income": None}, "annual_income"),  # empty
        ({"typo": 1}, "typo"),  # unknown field
    ],
)
def test_invalid_input_names_the_field(valid_inputs, changes, field):
    response = client.post("/predict/clustering", json=valid_inputs["clustering"] | changes)
    assert response.status_code == 422
    assert response.json()["error"] == "Invalid input"
    assert response.json()["details"][0]["field"] == field


def test_missing_field():
    response = client.post("/predict/clustering", json={"annual_income": 50})
    assert response.status_code == 422
    assert response.json()["details"][0]["field"] == "spending_score"


def test_more_bedrooms_than_rooms(valid_inputs):
    record = valid_inputs["regression"] | {"AveRooms": 2, "AveBedrms": 5}
    response = client.post("/predict/regression", json=record)
    assert response.status_code == 422
    assert "AveBedrms cannot be greater" in response.json()["details"][0]["message"]


def test_missing_model_gives_clear_error(valid_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(predict_module, "MODELS_DIR", tmp_path)
    predict_module.load_model.cache_clear()
    response = client.post("/predict/regression", json=valid_inputs["regression"])
    assert response.status_code == 503
    assert "train_all" in response.json()["error"]


@pytest.fixture
def custom_models(tmp_path, monkeypatch):
    """Look for custom models in an empty folder."""
    monkeypatch.setattr(general, "MODELS_DIR", tmp_path)
    load_custom.cache_clear()
    yield
    load_custom.cache_clear()


def test_custom_model_missing(custom_models):
    response = client.post("/predict/custom/regression", json={})
    assert response.status_code == 404
    assert "train_custom" in response.json()["error"]


@pytest.mark.parametrize(
    ("task", "file", "target", "answer"),
    [
        ("regression", "car_fuel_economy.csv", "mpg", "predicted_mpg"),
        ("classification", "penguins.csv", "species", "predicted_species"),
        ("clustering", "wine.csv", None, "cluster"),
    ],
)
def test_custom_model_is_served(custom_models, task, file, target, answer):
    bundle = train_file(task, DATA_DIR / "samples" / file, target)
    general.save_bundle(bundle, general.model_file(task))
    features = client.get(f"/custom/{task}").json()["features"]
    row = {f["name"]: f.get("default", f.get("choices", [""])[0]) for f in features}

    response = client.post(f"/predict/custom/{task}", json=row)
    assert response.status_code == 200
    assert answer in response.json()
    assert response.json()["warnings"] == []

    first = features[0]
    far = client.post(f"/predict/custom/{task}", json=row | {first["name"]: first["max"] * 100})
    assert "outside the training range" in far.json()["warnings"][0]
    wrong = client.post(f"/predict/custom/{task}", json=row | {first["name"]: "abc"})
    assert wrong.status_code == 422
    assert wrong.json()["details"][0]["field"] == first["name"]
