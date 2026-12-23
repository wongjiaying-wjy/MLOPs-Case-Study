"""Classification project: benign or malignant."""

import streamlit as st

from mlops_lab import charts, ui
from mlops_lab.config import DISCLAIMER
from mlops_lab.data import load_cancer
from mlops_lab.eda_ui import show_eda
from mlops_lab.predict import load_metrics

TARGET = "malignant"
CLASSES = ["benign", "malignant"]

st.title("Breast cancer classification")
st.warning(DISCLAIMER)
st.write("Classify a tumour as benign or malignant from ten cell measurements.")


@st.cache_data
def get_data():
    """Cache the data, because Streamlit reruns this file on every click."""
    return load_cancer()


@st.fragment
def show_predict():
    """Form, result and what-if chart."""
    st.button(
        "Fill in a random real case",
        on_click=ui.load_example,
        args=("classification", get_data(), TARGET),
        key="classification_random",
    )
    values = ui.input_form("classification")
    result = ui.predict_or_explain("classification", values) if values else None
    if not result:
        return
    cells = st.columns(3)
    cells[0].metric("Prediction", result["diagnosis"].capitalize())
    cells[1].metric("Probability of malignant", f"{result['probability_malignant']:.0%}")
    actual = ui.true_answer("classification", values)
    if actual is not None:
        cells[2].metric("Real diagnosis", CLASSES[int(actual)].capitalize())
    ui.show_what_if(
        "classification",
        values,
        lambda model, table: model.predict_proba(table)[:, 1],
        "Probability of malignant",
        (0, 1),
    )


explore, results, predict = st.tabs(ui.TABS)
with explore:
    data = get_data()
    named = data.assign(diagnosis=data[TARGET].map(dict(enumerate(CLASSES))))
    show_eda(named.drop(columns=TARGET), "cancer_eda", "diagnosis")
with results:
    metrics = load_metrics("classification")
    st.success(f"Selected model: {metrics['selected_model']}")
    ui.show_candidates(metrics, "cancer")
    st.caption(
        "Precision: of the cases called malignant, how many were. "
        "Recall: of the malignant cases, how many were found. F1 combines both."
    )
    names = list(metrics["candidates"])
    shown = st.selectbox("Confusion matrix of", names, names.index(metrics["selected_model"]))
    st.plotly_chart(charts.confusion(metrics["candidates"][shown]["confusion_matrix"], CLASSES))
with predict:
    show_predict()
