"""Clustering project: find groups of similar customers."""

import pandas as pd
import streamlit as st

from mlops_lab import charts, ui
from mlops_lab.config import feature_names
from mlops_lab.data import load_customers
from mlops_lab.eda_ui import show_eda
from mlops_lab.predict import load_metrics, load_model

INCOME, SPENDING = feature_names("clustering")

st.title("Customer segmentation")
st.write("Group customers by income and spending. The data is synthetic (computer generated).")

metrics = load_metrics("clustering")
customers = load_customers()
labels = load_model("clustering").predict(customers)


@st.fragment
def show_predict():
    """Form, segment and position on the chart."""
    values = ui.input_form("clustering")
    result = ui.predict_or_explain("clustering", values) if values else None
    if result:
        st.metric(f"Cluster {result['cluster']}", result["segment"])
        st.plotly_chart(
            charts.cluster_scatter(
                customers, labels, INCOME, SPENDING, result["cluster"], new_point=values
            )
        )


@st.fragment
def show_segments():
    """Look at one segment at a time."""
    clusters = metrics["clusters"]
    names = {f"{cluster['cluster']}: {cluster['name']}": cluster for cluster in clusters}
    shown = names[st.selectbox("Highlight segment", list(names))]
    st.plotly_chart(charts.cluster_scatter(customers, labels, INCOME, SPENDING, shown["cluster"]))
    st.dataframe(pd.DataFrame(clusters), hide_index=True)


explore, results, predict = st.tabs(ui.TABS)
with explore:
    show_eda(customers, "customer_eda")
with results:
    st.success(f"{metrics['selected_model']}, silhouette {metrics['silhouette']:.2f}")
    search = pd.DataFrame(metrics["k_search"])
    left, right = st.columns(2)
    left.plotly_chart(charts.search_line(search, "inertia", "Elbow method", metrics["best_k"]))
    right.plotly_chart(
        charts.search_line(search, "silhouette", "Silhouette score", metrics["best_k"])
    )
    st.caption(
        "Elbow: look for the k where the line stops falling quickly. "
        "Silhouette: higher means better separated clusters (maximum 1)."
    )
    show_segments()
with predict:
    show_predict()
