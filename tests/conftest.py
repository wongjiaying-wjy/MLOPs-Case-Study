"""Shared test setup."""

import pytest

from mlops_lab.config import FEATURES


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    """Keep test runs out of the student's own MLflow history and API."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.delenv("API_URL", raising=False)


@pytest.fixture
def valid_inputs():
    """Return a correct input record for every task."""
    return {
        task: {name: feature.default for name, feature in features.items()}
        for task, features in FEATURES.items()
    }
