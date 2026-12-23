"""Settings shared by training, the API and the web app.

Keeping them in one file means a change here is picked up everywhere.
"""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

HOUSING_CSV = DATA_DIR / "california_housing.csv"
CUSTOMERS_CSV = DATA_DIR / "customers.csv"

# A fixed seed makes "random" steps repeatable, so everyone sees the same results.
SEED = 42
TEST_SIZE = 0.2

TASKS = ("regression", "classification", "clustering")

DISCLAIMER = "For education only, not for medical use."


@dataclass(frozen=True)
class Feature:
    """One model input: its label, allowed range and starting value."""

    label: str
    min: float
    max: float
    default: float
    step: float


# The ranges are close to those in the training data. A model is unreliable on
# values it has never seen, so the API and the web app refuse them.
FEATURES = {
    "regression": {
        "MedInc": Feature("Median income (x $10,000)", 0.4, 15.1, 3.9, 0.1),
        "HouseAge": Feature("Median house age (years)", 1, 52, 29, 1),
        "AveRooms": Feature("Average rooms per household", 0.5, 20, 5.2, 0.1),
        "AveBedrms": Feature("Average bedrooms per household", 0.3, 6, 1.0, 0.1),
        "Population": Feature("Population of the area", 3, 36000, 1200, 50),
        "AveOccup": Feature("Average people per household", 0.5, 20, 2.8, 0.1),
        "Latitude": Feature("Latitude", 32.5, 42.0, 34.1, 0.1),
        "Longitude": Feature("Longitude", -124.4, -114.3, -118.3, 0.1),
    },
    "classification": {
        "mean_radius": Feature("Mean radius", 6, 29, 14.1, 0.1),
        "mean_texture": Feature("Mean texture", 9, 40, 19.3, 0.1),
        "mean_perimeter": Feature("Mean perimeter", 43, 190, 92.0, 0.5),
        "mean_area": Feature("Mean area", 140, 2510, 655.0, 5),
        "mean_smoothness": Feature("Mean smoothness", 0.05, 0.17, 0.096, 0.001),
        "mean_compactness": Feature("Mean compactness", 0.01, 0.35, 0.104, 0.001),
        "mean_concavity": Feature("Mean concavity", 0.0, 0.43, 0.089, 0.001),
        "mean_concave_points": Feature("Mean concave points", 0.0, 0.21, 0.049, 0.001),
        "mean_symmetry": Feature("Mean symmetry", 0.1, 0.31, 0.181, 0.001),
        "mean_fractal_dimension": Feature("Mean fractal dimension", 0.04, 0.1, 0.063, 0.001),
    },
    "clustering": {
        "annual_income": Feature("Annual income (thousands)", 10, 150, 60, 1),
        "spending_score": Feature("Spending score (1-100)", 1, 100, 50, 1),
    },
}


def feature_names(task):
    """Return the input column names for a task, in the order the model expects."""
    return list(FEATURES[task])
