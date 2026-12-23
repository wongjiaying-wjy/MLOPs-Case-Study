"""Check that training works and that the saved models are good enough."""

import joblib
import pytest

from mlops_lab import train_classification, train_clustering, train_regression
from mlops_lab.config import MODELS_DIR, feature_names
from mlops_lab.data import load_cancer, load_customers, load_housing, make_customers
from mlops_lab.predict import load_metrics


def test_regression_training(tmp_path):
    # A sample keeps the test fast. We test the code here, not the accuracy.
    data = load_housing().sample(1000, random_state=0)
    metrics = train_regression.train(data, tmp_path)
    assert set(metrics["candidates"]) == {"Linear Regression", "Random Forest"}
    model = joblib.load(tmp_path / "regression.joblib")
    assert len(model.predict(data[feature_names("regression")].head(3))) == 3


def test_classification_training(tmp_path):
    metrics = train_classification.train(load_cancer(), tmp_path)
    assert set(metrics["candidates"]) == {"Logistic Regression", "Random Forest"}
    assert (tmp_path / "classification.joblib").exists()


def test_clustering_training(tmp_path):
    metrics = train_clustering.train(load_customers(), tmp_path)
    assert metrics["best_k"] == 5
    assert sum(cluster["customers"] for cluster in metrics["clusters"]) == 500


def test_customer_data_is_repeatable():
    assert make_customers().equals(make_customers())


# Quality gates: CI fails if someone commits a weak model.
def test_saved_models_meet_quality_gates():
    regression, classification = load_metrics("regression"), load_metrics("classification")
    assert regression["candidates"][regression["selected_model"]]["r2"] > 0.75
    assert classification["candidates"][classification["selected_model"]]["recall"] > 0.90
    assert load_metrics("clustering")["silhouette"] > 0.60


@pytest.mark.parametrize("pattern", ["*.joblib"])
def test_models_are_small_enough_for_github(pattern):
    total = sum(path.stat().st_size for path in MODELS_DIR.glob(pattern))
    assert total < 50 * 1024 * 1024
