"""Clustering page: find groups without labels."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mlops_lab.config import feature_names
from mlops_lab.data import load_customers
from mlops_lab.predict import load_metrics, load_model
from mlops_lab.ui import (
    BLUE,
    GREY,
    INK,
    ORANGE,
    input_form,
    predict_or_explain,
    show_source,
    tidy,
)

st.set_page_config(page_title="Customer segments", page_icon="🛍️")
show_source()
st.title("Customer segmentation")
st.write("Group customers by income and spending. The data is synthetic (computer generated).")


def segment_chart(customers, clusters, cluster_id, values):
    """Highlight the predicted segment and mark the new customer."""
    inside = load_model("clustering").predict(customers[feature_names("clustering")]) == cluster_id
    figure = go.Figure()
    for data, colour in ((customers[~inside], GREY), (customers[inside], BLUE)):
        figure.add_scatter(
            x=data["annual_income"],
            y=data["spending_score"],
            mode="markers",
            marker={"color": colour, "size": 8, "line": {"color": "white", "width": 1}},
            hovertemplate="Income %{x}<br>Spending %{y}<extra></extra>",
        )
    figure.add_scatter(
        x=[values["annual_income"]],
        y=[values["spending_score"]],
        mode="markers",
        marker={"color": ORANGE, "size": 18, "symbol": "star", "line": {"color": INK, "width": 1}},
        hovertemplate="New customer<br>Income %{x}<br>Spending %{y}<extra></extra>",
    )
    for cluster in clusters:
        figure.add_annotation(
            x=cluster["mean_income"],
            y=cluster["mean_spending"],
            showarrow=False,
            # Move the label above the cluster, so it does not hide the star.
            yshift=72,
            text=f"<b>Cluster {cluster['cluster']}</b>",
            bgcolor="rgba(255,255,255,0.8)",
        )
    figure.update_layout(
        title="Star = new customer, blue = their segment",
        xaxis_title="Annual income (thousands)",
        yaxis_title="Spending score",
        yaxis_range=[0, 120],
    )
    return tidy(figure, height=440)


def search_chart(search, column, title, best_k):
    """Draw one score against k and mark the chosen k."""
    figure = go.Figure(
        go.Scatter(
            x=search["k"],
            y=search[column],
            mode="lines+markers",
            line={"color": BLUE, "width": 2},
            marker_size=8,
            hovertemplate="k = %{x}<br>%{y}<extra></extra>",
        )
    )
    figure.add_vline(x=best_k, line_dash="dot", line_color=INK, annotation_text=f"k = {best_k}")
    figure.update_layout(title=title, xaxis_title="Number of clusters (k)")
    return tidy(figure, height=300)


metrics = load_metrics("clustering")
values = input_form("clustering")
result = predict_or_explain("clustering", values) if values else None
if result:
    st.metric(f"Cluster {result['cluster']}", result["segment"])
    st.plotly_chart(segment_chart(load_customers(), metrics["clusters"], result["cluster"], values))

st.subheader("The segments")
st.dataframe(pd.DataFrame(metrics["clusters"]), hide_index=True)

st.subheader("Model metrics: choosing k")
st.write(f"Selected: **{metrics['selected_model']}**, silhouette {metrics['silhouette']:.2f}")
search = pd.DataFrame(metrics["k_search"])
left, right = st.columns(2)
left.plotly_chart(search_chart(search, "inertia", "Elbow method", metrics["best_k"]))
right.plotly_chart(search_chart(search, "silhouette", "Silhouette score", metrics["best_k"]))
st.caption(
    "Elbow: look for the k where the line stops falling quickly. "
    "Silhouette: higher means better separated clusters (maximum 1)."
)
