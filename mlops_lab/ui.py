"""Shared parts of the three ready-made project pages (MLOps stage: web app)."""

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from mlops_lab import charts
from mlops_lab.client import PredictionError, api_url, get_prediction
from mlops_lab.config import FEATURES, SEED, TEST_SIZE, feature_names
from mlops_lab.predict import load_model

TABS = ["1. Explore data (EDA)", "2. Model results", "3. Predict"]


def show_source():
    """Tell students which path the prediction takes."""
    source = f"API at `{api_url()}`" if api_url() else "saved models (no API_URL set)"
    st.sidebar.caption(f"Predictions come from: {source}")


def test_examples(task, data, target):
    """Return the rows that the model did not see in training.

    The same seed and settings as in the training script give the same split.
    """
    stratify = data[target] if task == "classification" else None
    _, test = train_test_split(data, test_size=TEST_SIZE, random_state=SEED, stratify=stratify)
    for name, feature in FEATURES[task].items():
        test = test[test[name].between(feature.min, feature.max)]
    return test


def load_example(task, data, target):
    """Copy a random real row into the form and remember the true answer."""
    row = test_examples(task, data, target).sample(1).iloc[0]
    inputs = {name: float(row[name]) for name in feature_names(task)}
    for name, value in inputs.items():
        st.session_state[f"{task}_{name}"] = value
    st.session_state[f"{task}_example"] = (inputs, float(row[target]))
    st.session_state[f"{task}_values"] = inputs


def input_form(task):
    """Draw one input per feature. The last submitted values are remembered."""
    values = {}
    with st.form(f"{task}_form"):
        columns = st.columns(2)
        for i, (name, feature) in enumerate(FEATURES[task].items()):
            decimals = len(str(feature.step).partition(".")[2])
            st.session_state.setdefault(f"{task}_{name}", float(feature.default))
            values[name] = columns[i % 2].number_input(
                feature.label,
                min_value=float(feature.min),
                max_value=float(feature.max),
                step=float(feature.step),
                format=f"%.{decimals}f",
                help=f"Allowed: {feature.min} to {feature.max}",
                key=f"{task}_{name}",
            )
        if st.form_submit_button("Predict", type="primary"):
            st.session_state[f"{task}_values"] = values
    return st.session_state.get(f"{task}_values")


def true_answer(task, values):
    """Return the real answer if the values are an unchanged example."""
    inputs, answer = st.session_state.get(f"{task}_example", (None, None))
    return answer if inputs == values else None


def predict_or_explain(task, values):
    """Get a prediction, or show a readable error and return None."""
    try:
        return get_prediction(task, values)
    except PredictionError as error:
        st.error(str(error))
    except FileNotFoundError:
        st.error("Model not found. Run: python -m mlops_lab.train_all")
    return None


def show_candidates(metrics, key):
    """Compare the trained models in a chart and a table."""
    candidates = metrics["candidates"]
    names = [name for name in next(iter(candidates.values())) if name != "confusion_matrix"]
    chosen = st.segmented_control("Metric", names, default=names[0], key=f"{key}_metric")
    st.plotly_chart(
        charts.compare_models(candidates, chosen or names[0], metrics["selected_model"])
    )
    st.dataframe(pd.DataFrame(candidates).T[names].astype(float).round(3))
    st.caption(
        f"{names[0]} is the cross-validation score on the training data, used to choose "
        "the model. The other scores come from the unseen test data."
    )


def show_what_if(task, values, to_output, output_name, limits):
    """Change one input across its range and keep the others fixed."""
    labels = {feature.label: name for name, feature in FEATURES[task].items()}
    label = st.selectbox("What if I change", list(labels), key=f"{task}_what_if")
    name = labels[label]
    feature = FEATURES[task][name]
    steps = [feature.min + (feature.max - feature.min) * i / 40 for i in range(41)]
    table = pd.DataFrame([{**values, name: value} for value in steps])[feature_names(task)]
    # Uses the local model: 41 separate API calls would be slow.
    outputs = to_output(load_model(task), table)
    st.plotly_chart(charts.what_if(steps, outputs, values[name], label, output_name, limits))
    st.caption("This shows what the model learned, not proof of cause and effect.")
