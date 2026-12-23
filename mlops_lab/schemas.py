"""Input rules (MLOps stage: serving).

Pydantic is a library that checks data against rules. Bad values are rejected
here, before they reach a model.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mlops_lab.config import FEATURES


def limited(task, name):
    """Build a rule from the range stored in config.py."""
    feature = FEATURES[task][name]
    return Field(
        ge=feature.min, le=feature.max, description=feature.label, examples=[feature.default]
    )


class StrictModel(BaseModel):
    """Reject unknown fields, so a misspelt name causes an error."""

    model_config = ConfigDict(extra="forbid")


class HouseInput(StrictModel):
    MedInc: float = limited("regression", "MedInc")
    HouseAge: float = limited("regression", "HouseAge")
    AveRooms: float = limited("regression", "AveRooms")
    AveBedrms: float = limited("regression", "AveBedrms")
    Population: float = limited("regression", "Population")
    AveOccup: float = limited("regression", "AveOccup")
    Latitude: float = limited("regression", "Latitude")
    Longitude: float = limited("regression", "Longitude")

    @model_validator(mode="after")
    def bedrooms_fit_in_rooms(self):
        """Each value can be valid alone but impossible together."""
        if self.AveBedrms > self.AveRooms:
            raise ValueError("AveBedrms cannot be greater than AveRooms")
        return self


class CancerInput(StrictModel):
    mean_radius: float = limited("classification", "mean_radius")
    mean_texture: float = limited("classification", "mean_texture")
    mean_perimeter: float = limited("classification", "mean_perimeter")
    mean_area: float = limited("classification", "mean_area")
    mean_smoothness: float = limited("classification", "mean_smoothness")
    mean_compactness: float = limited("classification", "mean_compactness")
    mean_concavity: float = limited("classification", "mean_concavity")
    mean_concave_points: float = limited("classification", "mean_concave_points")
    mean_symmetry: float = limited("classification", "mean_symmetry")
    mean_fractal_dimension: float = limited("classification", "mean_fractal_dimension")


class CustomerInput(StrictModel):
    annual_income: float = limited("clustering", "annual_income")
    spending_score: float = limited("clustering", "spending_score")


SCHEMAS = {
    "regression": HouseInput,
    "classification": CancerInput,
    "clustering": CustomerInput,
}


def readable_errors(errors):
    """Turn Pydantic's detailed errors into short field + message pairs."""
    return [
        {
            # FastAPI adds "body" to the location, which does not help the reader.
            "field": ".".join(str(part) for part in error["loc"] if part != "body") or "input",
            "message": error["msg"].removeprefix("Value error, "),
        }
        for error in errors
    ]
