"""Train the breast cancer model (MLOps stages: train, evaluate, save).

For education only, not for medical use.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlops_lab.config import MODELS_DIR, SEED, TEST_SIZE, feature_names
from mlops_lab.data import load_cancer
from mlops_lab.tracking import log_run, save_model

TARGET = "malignant"


def build_candidates():
    """Return the models to compare. Each Pipeline includes its preprocessing."""
    return {
        # Logistic Regression needs inputs on a similar scale. Trees do not.
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
        ),
    }


def evaluate(model, X_test, y_test):
    """Measure performance on unseen data. The positive class is malignant."""
    predicted = model.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted)), 4),
        "recall": round(float(recall_score(y_test, predicted)), 4),
        "f1": round(float(f1_score(y_test, predicted)), 4),
    }


def train(data=None, output_dir=MODELS_DIR):
    """Compare the candidates, then save the best one and all the metrics."""
    data = load_cancer() if data is None else data
    # stratify keeps the same share of malignant cases in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        data[feature_names("classification")],
        data[TARGET],
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=data[TARGET],
    )

    models, results = build_candidates(), {}
    for name, model in models.items():
        # Choose with the training data only, so the test score stays honest.
        cv_f1 = cross_val_score(model, X_train, y_train, cv=5, scoring="f1").mean()
        model.fit(X_train, y_train)
        scores = {"cv_f1": round(float(cv_f1), 4), **evaluate(model, X_test, y_test)}
        log_run("classification", name, {"model": name, "rows": len(data)}, scores)
        # Rows = actual, columns = predicted, in the order benign, malignant.
        matrix = confusion_matrix(y_test, model.predict(X_test)).tolist()
        results[name] = {**scores, "confusion_matrix": matrix}

    best = max(results, key=lambda name: results[name]["cv_f1"])
    metrics = {"selected_model": best, "candidates": results}
    save_model("classification", models[best], metrics, output_dir)
    return metrics


if __name__ == "__main__":
    print(train())
