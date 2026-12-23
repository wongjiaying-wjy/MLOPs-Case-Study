"""Clustering on your own data."""

import streamlit as st

from mlops_lab.studio_ui import show_studio

st.title("Clustering with your own data")
st.write("Find groups of similar rows in your own data. No target column is needed.")
show_studio("clustering")
