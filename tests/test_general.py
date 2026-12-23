"""Check the "own data" code with the messy files that students really upload."""

import io

import numpy as np
import pandas as pd
import pytest

from mlops_lab.general import BASELINE, predict_table, train_clusters, train_supervised
from mlops_lab.profiling import DataError, column_role, quality_notes, read_table

ROWS = 120


@pytest.fixture
def messy():
    """A table with an ID, a date, gaps, text numbers and an unused column."""
    rng = np.random.default_rng(0)
    hours = rng.uniform(0, 10, ROWS)
    return pd.DataFrame(
        {
            "student_id": range(1, ROWS + 1),
            " hours ": np.where(np.arange(ROWS) % 10 == 0, np.nan, hours),
            "fee": [f"{value:,}" for value in rng.integers(1000, 9000, ROWS)],
            "course": rng.choice(["AI", "Réseaux", "Data"], ROWS),
            "country": "MY",
            "mark": 40 + 5 * hours + rng.normal(0, 2, ROWS),
            "result": np.where(hours > 4, "pass", "fail"),
        }
    )


def test_reads_separator_encoding_and_text_numbers(messy):
    raw = messy.to_csv(index=False, sep=";").encode("cp1252")
    data = read_table("marks.csv", raw)
    assert "hours" in data.columns
    assert pd.api.types.is_numeric_dtype(data["fee"])
    assert "Réseaux" in set(data["course"])


def test_reads_excel_with_dates(messy):
    buffer = io.BytesIO()
    messy.assign(date=pd.date_range("2025-01-01", periods=ROWS)).to_excel(buffer)
    data = read_table("marks.xlsx", buffer.getvalue())
    assert column_role(data["date"]) == ("ignore", "date")
    assert not any(name.startswith("Unnamed") for name in data.columns)


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("empty.csv", b""),
        ("small.csv", b"a,b\n1,2\n"),
        ("fake.xlsx", b"this is not Excel"),
        ("one_column.csv", b"a\n" + b"1\n2\n" * 30),
    ],
)
def test_bad_files_give_a_clear_error(name, raw):
    with pytest.raises(DataError):
        read_table(name, raw)


def test_roles_and_quality_notes(messy):
    data = read_table("marks.csv", messy.to_csv(index=False).encode())
    assert column_role(data["student_id"])[1] == "row identifier"
    assert column_role(data["country"])[1] == "only one value"
    notes = " ".join(quality_notes(data.assign(copy=data["mark"] * 2), "mark"))
    assert "missing values" in notes
    assert "data leakage" in notes


@pytest.mark.parametrize(("task", "target"), [("regression", "mark"), ("classification", "result")])
def test_training_handles_gaps_and_new_categories(messy, task, target):
    data = read_table("marks.csv", messy.to_csv(index=False).encode())
    bundle = train_supervised(data, task, target, ["hours", "fee", "course"], trees=20, folds=3)
    assert bundle["info"]["selected_model"] != BASELINE
    assert bundle["info"]["beats_baseline"]
    new = pd.DataFrame({"hours": [None, "bad"], "fee": [2000, 1e9], "course": ["Art", None]})
    assert len(predict_table(bundle, new)) == 2


def test_number_classes_and_rare_classes():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.normal(size=105), "grade": [1.0] * 50 + [2.0] * 50 + [3.0] * 5})
    info = train_supervised(data, "classification", "grade", ["x"], trees=20, folds=3)["info"]
    assert info["classes"] == ["1", "2"]
    assert "3" in info["notes"][0]


def test_useless_features_are_reported():
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"noise": rng.normal(size=200), "y": rng.normal(size=200)})
    assert not train_supervised(data, "regression", "y", ["noise"], trees=20)["info"][
        "beats_baseline"
    ]


def test_wrong_choices_give_a_clear_error(messy):
    data = read_table("marks.csv", messy.to_csv(index=False).encode())
    with pytest.raises(DataError, match="contains text"):
        train_supervised(data, "regression", "result", ["hours"])
    with pytest.raises(DataError, match="two numeric"):
        train_clusters(data, ["hours"])
    bundle = train_clusters(data, ["hours", "mark"], k=3)
    assert len(bundle["info"]["clusters"]) == 3
    with pytest.raises(DataError, match="Missing columns: hours"):
        predict_table(bundle, pd.DataFrame({"mark": [50]}))
