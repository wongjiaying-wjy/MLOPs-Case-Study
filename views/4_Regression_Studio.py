"""Regression on your own data."""

import streamlit as st

from mlops_lab.studio_ui import show_studio

st.title("Regression with your own data")
st.write("Predict a number from your own data, such as a price, a score or a quantity.")
show_studio("regression")
