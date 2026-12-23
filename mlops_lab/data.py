"""Load or create the three datasets (MLOps stage: data)."""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from mlops_lab.config import CUSTOMERS_CSV, HOUSING_CSV, SEED, feature_names


def load_housing():
    """California Housing: one row per district, price in units of $100,000."""
    return pd.read_csv(HOUSING_CSV)


def load_cancer():
    """Breast cancer measurements, with malignant = 1.

    scikit-learn uses malignant = 0. We swap it, because the "positive" class
    should be the one we want to detect. Recall then answers the useful question:
    "how many of the cancers did we find?"
    """
    raw = load_breast_cancer(as_frame=True)
    data = raw.data.rename(columns=lambda name: name.replace(" ", "_"))
    # Ten inputs instead of thirty keeps the web form usable.
    data = data[feature_names("classification")].copy()
    data["malignant"] = 1 - raw.target
    return data


def make_customers():
    """Generate 500 synthetic customers around five spending patterns."""
    rng = np.random.default_rng(SEED)
    # (income centre, spending centre, income spread, spending spread, customers)
    groups = [
        (28, 22, 6, 7, 90),
        (28, 80, 6, 7, 90),
        (60, 50, 8, 7, 140),
        (98, 20, 11, 7, 90),
        (98, 82, 11, 7, 90),
    ]
    parts = [
        pd.DataFrame(
            {
                "annual_income": rng.normal(income, income_sd, size),
                "spending_score": rng.normal(spending, spending_sd, size),
            }
        )
        for income, spending, income_sd, spending_sd, size in groups
    ]
    data = pd.concat(parts, ignore_index=True)
    data["annual_income"] = data["annual_income"].clip(10, 150).round(1)
    data["spending_score"] = data["spending_score"].clip(1, 100).round(0)
    # Shuffle, so the row order does not give away the groups.
    return data.sample(frac=1, random_state=SEED).reset_index(drop=True)


def load_customers():
    """Read the customer file, creating it the first time."""
    if not CUSTOMERS_CSV.exists():
        make_customers().to_csv(CUSTOMERS_CSV, index=False)
    return pd.read_csv(CUSTOMERS_CSV)
