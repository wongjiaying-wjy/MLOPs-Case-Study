"""Regression project: predict the price of a house."""

import streamlit as st

from mlops_lab import ui
from mlops_lab.data import load_housing
from mlops_lab.eda_ui import show_eda
from mlops_lab.predict import load_metrics

TARGET = "MedHouseVal"

st.title("House price prediction")
st.write("Estimate the median house price of a California district, using 1990 census data.")


@st.cache_data
def get_data():
    """Cache the data, because Streamlit reruns this file on every click."""
    return load_housing()


@st.fragment
def show_predict():
    """Form, result, position among all districts and what-if chart."""
    st.button(
        "Fill in a random real district",
        on_click=ui.load_example,
        args=("regression", get_data(), TARGET),
        key="regression_random",
    )
    values = ui.input_form("regression")
    result = ui.predict_or_explain("regression", values) if values else None
    if not result:
        return
    price = result["predicted_price_usd"]
    left, right = st.columns(2)
    left.metric("Predicted median price", f"${price:,.0f}")
    actual = ui.true_answer("regression", values)
    if actual:
        right.metric(
            "Real price of this district",
            f"${actual * 100_000:,.0f}",
            f"prediction is {price - actual * 100_000:+,.0f} off",
            delta_color="off",
        )
    prices = (get_data()[TARGET] * 100_000).rename("price (USD)")
    st.write(f"This is higher than {(prices < price).mean():.0%} of all districts.")
    ui.show_what_if(
        "regression",
        values,
        lambda model, table: model.predict(table) * 100_000,
        "Predicted price (USD)",
        (0, 500_000),
    )


explore, results, predict = st.tabs(ui.TABS)
with explore:
    st.caption(
        "MedHouseVal is the target: the median price in units of $100,000. Prices above "
        "$500,000 were recorded as $500,001. Tip: plot Longitude against Latitude, "
        "coloured by MedHouseVal, to draw a price map."
    )
    show_eda(get_data(), "house_eda", TARGET)
with results:
    metrics = load_metrics("regression")
    st.success(f"Selected model: {metrics['selected_model']}")
    ui.show_candidates(metrics, "house")
    st.caption(
        "MAE and RMSE are errors in units of $100,000 (lower is better). "
        "R2 is the share of price variation explained (1 is perfect)."
    )
with predict:
    show_predict()
