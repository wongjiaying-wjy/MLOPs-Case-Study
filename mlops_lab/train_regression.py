"""Train the house price model (MLOps stages: train, evaluate, save)."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlops_lab.config import MODELS_DIR, SEED, TEST_SIZE, feature_names
from mlops_lab.data import load_housing
from mlops_lab.tracking import log_run, save_model

TARGET = "MedHouseVal"


def build_candidates():
    """Return the models to compare. Each Pipeline includes its preprocessing."""
    return {
        # 207 districts have no bedroom count, so missing values are filled first.
        "Linear Regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()
        ),
        # The limits on tree count and leaf size keep the saved file small.
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=80, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=-1
            ),
        ),
    }


def evaluate(model, X_test, y_test):
    """Measure the errors on data the model has never seen."""
    predicted = model.predict(X_test)
    return {
        "mae": round(float(mean_absolute_error(y_test, predicted)), 4),
        "rmse": round(float(root_mean_squared_error(y_test, predicted)), 4),
        "r2": round(float(r2_score(y_test, predicted)), 4),
    }


def train(data=None, output_dir=MODELS_DIR):
    """Compare the candidates, then save the best one and all the metrics."""
    data = load_housing() if data is None else data
    X_train, X_test, y_train, y_test = train_test_split(
        data[feature_names("regression")], data[TARGET], test_size=TEST_SIZE, random_state=SEED
    )

    models, results = build_candidates(), {}
    for name, model in models.items():
        # Choose with cross-validation on the training data only. Choosing with the
        # test set would make the final score look better than it really is.
        cv_rmse = -cross_val_score(
            model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
        ).mean()
        model.fit(X_train, y_train)
        results[name] = {"cv_rmse": round(float(cv_rmse), 4), **evaluate(model, X_test, y_test)}
        log_run("regression", name, {"model": name, "rows": len(data)}, results[name])

    best = min(results, key=lambda name: results[name]["cv_rmse"])
    metrics = {"selected_model": best, "candidates": results}
    save_model("regression", models[best], metrics, output_dir)
    return metrics


if __name__ == "__main__":
    print(train())
