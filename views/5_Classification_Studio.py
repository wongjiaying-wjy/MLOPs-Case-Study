"""Classification on your own data."""

import streamlit as st

from mlops_lab.studio_ui import show_studio

st.title("Classification with your own data")
st.write("Predict a category from your own data, such as pass or fail.")
show_studio("classification")
