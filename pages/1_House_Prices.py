"""Regression page: predict a number."""

import plotly.graph_objects as go
import streamlit as st

from mlops_lab.data import load_housing
from mlops_lab.predict import load_metrics
from mlops_lab.ui import (
    BLUE,
    INK,
    input_form,
    predict_or_explain,
    show_candidates,
    show_source,
    tidy,
)

st.set_page_config(page_title="House prices", page_icon="🏠")
show_source()
st.title("House price prediction")
st.write("Estimate the median house price of a California district, using 1990 census data.")


@st.cache_data
def get_prices():
    """Cache the data, because Streamlit reruns this file on every click."""
    return load_housing()["MedHouseVal"] * 100_000


def price_chart(prices, prediction):
    """Show where the prediction falls among all districts."""
    figure = go.Figure(
        go.Histogram(
            x=prices,
            xbins={"start": 0, "end": 510_000, "size": 20_000},
            marker_color=BLUE,
            hovertemplate="$%{x}<br>%{y} districts<extra></extra>",
        )
    )
    figure.add_vline(
        x=prediction,
        line_width=2,
        line_color=INK,
        annotation_text=f"Prediction ${prediction:,.0f}",
        annotation_position="top",
    )
    figure.update_layout(
        title="Your prediction compared with all districts",
        bargap=0.08,
        xaxis_title="Median house price (USD)",
        yaxis_title="Districts",
    )
    return tidy(figure)


values = input_form("regression")
result = predict_or_explain("regression", values) if values else None
if result:
    price = result["predicted_price_usd"]
    st.metric("Predicted median price", f"${price:,.0f}")
    st.plotly_chart(price_chart(get_prices(), price))
    st.caption(
        "The last bar is tall because the census recorded every price above $500,000 as $500,001."
    )

show_candidates(load_metrics("regression"))
st.caption(
    "MAE and RMSE are errors in units of $100,000 (lower is better). "
    "R2 is the share of price variation explained (1 is perfect)."
)
