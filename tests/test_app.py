"""Open every web page without a browser and press Predict."""

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app
from mlops_lab.client import PredictionError, get_prediction
from mlops_lab.config import ROOT

VIEWS = ROOT / "views"
READY = sorted(VIEWS.glob("[123]_*.py"))
STUDIOS = sorted(VIEWS.glob("*_Studio.py"))
EDA_VIEWS = ["Overview", "One column", "Two columns", "Correlation", "Data quality"]


def test_home_page():
    page = AppTest.from_file(str(ROOT / "Home.py"), default_timeout=30).run()
    assert not page.exception


def open_page(path):
    """Open one page and check that it shows no error."""
    page = AppTest.from_file(str(path), default_timeout=60).run()
    assert not page.exception
    return page


def press(page, label):
    """Press the button with this text."""
    next(button for button in page.button if button.label == label).click().run()
    assert not page.exception
    assert not page.error


def metric_labels(page):
    return " ".join(metric.label for metric in page.metric)


@pytest.mark.parametrize("path", READY, ids=lambda path: path.stem)
def test_ready_made_page_predicts(path):
    page = open_page(path)
    before = len(page.metric)
    press(page, "Predict")
    assert len(page.metric) > before


def test_random_example_shows_the_real_answer():
    page = open_page(VIEWS / "1_House_Prices.py")
    press(page, "Fill in a random real district")
    assert "Real price" in metric_labels(page)


@pytest.mark.parametrize("path", READY + STUDIOS, ids=lambda path: path.stem)
def test_every_eda_view_opens(path):
    page = open_page(path)
    control = next(c for c in page.segmented_control if c.label == "View")
    for view in EDA_VIEWS:
        control.set_value(view).run()
        assert not page.exception, view


@pytest.mark.parametrize("path", STUDIOS, ids=lambda path: path.stem)
def test_studio_trains_and_predicts(path):
    page = open_page(path)
    press(page, "Train")
    labels = metric_labels(page)
    assert "Predicted" in labels or "Cluster" in labels


def test_studio_asks_to_retrain_after_a_change():
    page = open_page(VIEWS / "6_Clustering_Studio.py")
    press(page, "Train")
    features = next(box for box in page.multiselect if box.label.startswith("Features"))
    features.set_value(features.value[:3]).run()
    assert any("Train again" in info.value for info in page.info)


@pytest.mark.parametrize("task", ["regression", "classification", "clustering"])
def test_api_and_local_give_the_same_answer(task, valid_inputs, monkeypatch):
    local = get_prediction(task, valid_inputs[task])
    api = TestClient(app, base_url="http://api")
    monkeypatch.setenv("API_URL", "http://api/")
    # Send the web request to the test API instead of the network.
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: OkResponse(api, url, json))
    assert get_prediction(task, valid_inputs[task]) == local


class OkResponse:
    """The small part of a requests response that the client uses."""

    def __init__(self, api, url, json):
        response = api.post(url, json=json)
        self.status_code, self.ok, self.json = response.status_code, True, response.json


def test_unreachable_api_gives_clear_error(valid_inputs, monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    with pytest.raises(PredictionError, match="Cannot reach the API"):
        get_prediction("clustering", valid_inputs["clustering"])


def test_local_mode_also_validates(valid_inputs):
    with pytest.raises(PredictionError, match="annual_income"):
        get_prediction("clustering", valid_inputs["clustering"] | {"annual_income": 999})
