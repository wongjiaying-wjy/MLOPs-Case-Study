"""Entry point and menu of the web app. Start it with: streamlit run Home.py"""

import streamlit as st

from mlops_lab.ui import show_source

st.set_page_config(page_title="MLOps Lab", page_icon="🧪", layout="wide")

# Streamlit forgets controls that are not on screen. Writing the values back
# keeps the settings when the user visits another page and returns.
for key in st.session_state:
    if str(key).startswith("studio_"):
        st.session_state[key] = st.session_state[key]

READY = [
    st.Page("views/1_House_Prices.py", title="House prices", icon="🏠"),
    st.Page("views/2_Breast_Cancer.py", title="Breast cancer", icon="🔬"),
    st.Page("views/3_Customer_Segments.py", title="Customer segments", icon="🛍️"),
]
OWN_DATA = [
    st.Page("views/4_Regression_Studio.py", title="Regression", icon="📈"),
    st.Page("views/5_Classification_Studio.py", title="Classification", icon="🏷️"),
    st.Page("views/6_Clustering_Studio.py", title="Clustering", icon="🧩"),
]


def home():
    """Explain the two ways to use the app."""
    st.title("MLOps Lab")
    st.write(
        "**MLOps** means the practices that take a model from a notebook to a "
        "reliable service that people can use."
    )
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Use your own data")
        st.write("Upload a CSV or Excel file, explore it, train models and predict.")
        for page, text in zip(
            OWN_DATA,
            [
                "Regression: predict a number",
                "Classification: predict a category",
                "Clustering: find groups",
            ],
            strict=True,
        ):
            st.page_link(page, label=text)
    with right.container(border=True):
        st.subheader("Ready-made projects")
        st.write("Models trained in advance and served through the API.")
        for page, text in zip(
            READY,
            [
                "Regression: house prices",
                "Classification: breast cancer",
                "Clustering: customer segments",
            ],
            strict=True,
        ):
            st.page_link(page, label=text)
    st.subheader("Which project type do I need?")
    st.markdown(
        """
| Your question | Project type | Target column |
|---|---|---|
| How much? How many? | Regression | A number, such as price or exam mark |
| Which one? Yes or no? | Classification | A category, such as pass or fail |
| Which rows are similar? | Clustering | None |
"""
    )
    st.subheader("The workflow")
    st.markdown(
        "**Data** → **Explore (EDA)** → **Train** → **Evaluate** → **Save** → "
        "**Serve (API)** → **Use (this app)** → **Package (Docker)** → **Automate (CI/CD)**"
    )


page = st.navigation(
    {
        "": [st.Page(home, title="Home", icon="🧪", default=True)],
        "Use your own data": OWN_DATA,
        "Ready-made projects": READY,
    }
)
show_source()
page.run()
