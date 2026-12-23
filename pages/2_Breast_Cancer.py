"""Classification page: predict a category."""

import plotly.graph_objects as go
import streamlit as st

from mlops_lab.config import DISCLAIMER
from mlops_lab.predict import load_metrics
from mlops_lab.ui import input_form, predict_or_explain, show_candidates, show_source, tidy

st.set_page_config(page_title="Breast cancer", page_icon="🔬")
show_source()
st.title("Breast cancer classification")
st.warning(DISCLAIMER)
st.write("Classify a tumour as benign or malignant from ten cell measurements.")


def confusion_chart(matrix):
    """Show correct and wrong predictions for each class."""
    classes = ["benign", "malignant"]
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=classes,
            y=classes,
            xgap=2,
            ygap=2,
            showscale=False,
            # Light shades only, so the dark numbers stay readable in every cell.
            colorscale=[[0, "#eef5fe"], [1, "#84b9f3"]],
            text=matrix,
            texttemplate="%{text}",
            textfont_size=20,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z} cases<extra></extra>",
        )
    )
    figure.update_layout(
        title="Confusion matrix (test data)",
        xaxis_title="Predicted",
        yaxis_title="Actual",
    )
    figure.update_yaxes(autorange="reversed")
    return tidy(figure)


values = input_form("classification")
result = predict_or_explain("classification", values) if values else None
if result:
    left, right = st.columns(2)
    left.metric("Prediction", result["diagnosis"].capitalize())
    right.metric("Probability of malignant", f"{result['probability_malignant']:.0%}")

metrics = load_metrics("classification")
show_candidates(metrics)
st.caption(
    "Precision: of the cases called malignant, how many were. "
    "Recall: of the malignant cases, how many were found. F1 combines both."
)
st.plotly_chart(
    confusion_chart(metrics["candidates"][metrics["selected_model"]]["confusion_matrix"])
)
