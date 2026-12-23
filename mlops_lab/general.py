"""Train and use models on any table (MLOps stages: train, evaluate, serve).

A trained result is a "bundle": a dictionary with the model and its "info".
The info describes the inputs, so the web app and the API can build a form or
check a request without knowing the dataset in advance.
"""

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from mlops_lab.config import MODELS_DIR, SEED
from mlops_lab.profiling import DataError

BASELINE = "Baseline (no learning)"
MAX_ROWS = 20_000
MAX_CLASSES = 20
MIN_CLASS_ROWS = 10
# pos_label=None: "macro" looks at every class, so no class is the "positive" one.
F1_SCORER = make_scorer(f1_score, average="macro", pos_label=None, zero_division=0)
# A model must beat the baseline by 2%. A smaller gap can be pure luck.
CLEAR_GAIN = 0.02


# ---------- Inputs ----------


def describe_features(data, names):
    """Record what each input looks like, for forms and for checking requests."""
    features = []
    for name in names:
        column = data[name]
        if not pd.api.types.is_numeric_dtype(column):
            counts = column.astype(str)[column.notna()].value_counts()
            features.append({"name": name, "kind": "category", "choices": list(counts.index)})
        else:
            features.append(
                {
                    "name": name,
                    "kind": "number",
                    "min": float(column.min()),
                    "max": float(column.max()),
                    "default": float(column.median()),
                    "whole": bool((column.dropna() % 1 == 0).all()),
                }
            )
    return features


def prepare_inputs(data, features):
    """Give every column the type used in training. Bad numbers become missing."""
    missing = [feature["name"] for feature in features if feature["name"] not in data.columns]
    if missing:
        raise DataError(f"Missing columns: {', '.join(missing)}")
    result = {}
    for feature in features:
        column = data[feature["name"]]
        if feature["kind"] == "number":
            numbers = pd.to_numeric(column, errors="coerce").astype(float)
            result[feature["name"]] = numbers.replace([np.inf, -np.inf], np.nan)
        else:
            text = column.astype(object).where(column.notna(), np.nan)
            result[feature["name"]] = text.map(str, na_action="ignore").astype(object)
    return pd.DataFrame(result, index=data.index)


def build_preprocessing(features):
    """Fill gaps, scale the numbers and turn categories into 0/1 columns."""
    numbers = [feature["name"] for feature in features if feature["kind"] == "number"]
    categories = [feature["name"] for feature in features if feature["kind"] == "category"]
    return ColumnTransformer(
        [
            ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
            (
                "categories",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="(missing)"),
                    # New categories may appear later. Ignore them instead of failing.
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                categories,
            ),
        ]
    )


# ---------- Regression and classification ----------


def build_models(task, trees=100, max_depth=None):
    """Return the models to compare. max_depth=None means no limit."""
    forest = {
        "n_estimators": trees,
        "max_depth": max_depth,
        "min_samples_leaf": 2,
        "random_state": SEED,
    }
    tree = {"max_depth": max_depth, "min_samples_leaf": 5, "random_state": SEED}
    boosting = {"max_iter": trees, "max_depth": max_depth, "random_state": SEED}
    if task == "regression":
        return {
            BASELINE: DummyRegressor(),
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(**tree),
            "Random Forest": RandomForestRegressor(**forest),
            "Gradient Boosting": HistGradientBoostingRegressor(**boosting),
        }
    return {
        BASELINE: DummyClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(**tree),
        "Random Forest": RandomForestClassifier(**forest),
        "Gradient Boosting": HistGradientBoostingClassifier(**boosting),
    }


def score(task, actual, predicted):
    """Calculate the test metrics."""
    if task == "regression":
        scores = {
            "mae": mean_absolute_error(actual, predicted),
            "rmse": root_mean_squared_error(actual, predicted),
            "r2": r2_score(actual, predicted),
        }
    else:
        # "macro" gives every class the same weight, however rare it is.
        options = {"average": "macro", "zero_division": 0}
        scores = {
            "accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(actual, predicted, **options),
            "recall": recall_score(actual, predicted, **options),
            "f1": f1_score(actual, predicted, **options),
        }
    return {name: round(float(value), 4) for name, value in scores.items()}


def check_target(data, task, target):
    """Remove rows that cannot be used. Return the data and notes for the user."""
    notes = []
    data = data.dropna(subset=[target])
    if task == "regression":
        if not pd.api.types.is_numeric_dtype(data[target]):
            raise DataError(f"Regression needs a numeric target, but {target} contains text.")
    else:
        data = data.assign(**{target: data[target].map(class_label)})
        counts = data[target].value_counts()
        rare = list(counts[counts < MIN_CLASS_ROWS].index)
        if len(counts) - len(rare) > MAX_CLASSES:
            raise DataError(f"{target} has too many classes. Is this a regression problem?")
        if rare:
            notes.append(
                f"Left out classes with fewer than {MIN_CLASS_ROWS} rows: {', '.join(rare[:10])}"
            )
            data = data[~data[target].isin(rare)]
    if data[target].nunique() < 2 or len(data) < 30:
        raise DataError(f"Not enough usable rows, or only one value, in {target}.")
    if len(data) > MAX_ROWS:
        notes.append(f"Used a random sample of {MAX_ROWS:,} of {len(data):,} rows to save time.")
        data = data.sample(MAX_ROWS, random_state=SEED)
    return data, notes


def class_label(value):
    """Write whole numbers without a decimal point, so 1.0 becomes "1"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# One thread per training: many students can train at once without fighting for the CPU.
@threadpool_limits.wrap(limits=1)
def train_supervised(
    data,
    task,
    target,
    feature_names,
    models=None,
    test_size=0.2,
    folds=5,
    trees=100,
    max_depth=None,
    progress=None,
):
    """Compare models with cross-validation and return a bundle with the best one."""
    if not feature_names or target in feature_names:
        raise DataError("Choose at least one feature that is not the target.")
    data, notes = check_target(data, task, target)
    features = describe_features(data, feature_names)
    X, y = prepare_inputs(data, features), data[target]
    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=stratify
    )

    # Shuffle, because uploaded files are often sorted by date or by class.
    splitter = KFold if task == "regression" else StratifiedKFold
    cv = splitter(folds, shuffle=True, random_state=SEED)
    scoring = "neg_root_mean_squared_error" if task == "regression" else F1_SCORER
    cv_name = "cv_rmse" if task == "regression" else "cv_f1"

    available = build_models(task, trees, max_depth)
    names = [BASELINE] + [
        name for name in available if name in (models or available) and name != BASELINE
    ]
    if len(names) == 1:
        raise DataError("Choose at least one model.")
    fitted, candidates, predictions = {}, {}, {}
    for i, name in enumerate(names):
        if progress:
            progress(i / len(names), f"Training {name}")
        model = make_pipeline(build_preprocessing(features), available[name])
        cv_score = abs(cross_val_score(model, X_train, y_train, cv=cv, scoring=scoring).mean())
        fitted[name] = model.fit(X_train, y_train)
        predictions[name] = model.predict(X_test)
        candidates[name] = {
            cv_name: round(float(cv_score), 4),
            **score(task, y_test, predictions[name]),
        }

    best = pick_best(task, candidates, cv_name)
    info = {
        "task": task,
        "target": target,
        "target_range": [float(y.quantile(q)) for q in (0.05, 0.95)]
        if stratify is None
        else [0, 1],
        "features": features,
        "classes": [str(name) for name in fitted[best].classes_] if stratify is not None else [],
        "selected_model": best,
        "candidates": candidates,
        "beats_baseline": beats_baseline(
            task, candidates[best][cv_name], candidates[BASELINE][cv_name]
        ),
        "rows": len(data),
        "test_rows": len(y_test),
        "notes": notes,
        "scikit_learn": sklearn.__version__,
    }
    return {
        "model": fitted[best],
        "info": info,
        # Only for charts. Not saved with the model.
        "test": {"actual": y_test.to_numpy(), "predictions": predictions},
        "importance": measure_importance(fitted[best], X_test, y_test, scoring),
    }


def beats_baseline(task, best, baseline):
    """Check that the features really help."""
    if task == "regression":
        return best < baseline * (1 - CLEAR_GAIN)
    return best > baseline + CLEAR_GAIN


def pick_best(task, candidates, cv_name):
    """Lowest error for regression, highest F1 for classification."""
    names = [name for name in candidates if name != BASELINE]
    choose = min if task == "regression" else max
    return choose(names, key=lambda name: candidates[name][cv_name])


def measure_importance(model, X_test, y_test, scoring):
    """Shuffle one column at a time. The more the score drops, the more it matters."""
    X_test = X_test.head(1000)
    result = permutation_importance(
        model, X_test, y_test.head(1000), scoring=scoring, n_repeats=5, random_state=SEED
    )
    return pd.Series(result.importances_mean, index=X_test.columns).sort_values()


# ---------- Clustering ----------


@threadpool_limits.wrap(limits=1)
def train_clusters(data, feature_names, k=None, progress=None):
    """Group similar rows. k=None picks the k with the best silhouette score."""
    if len(feature_names) < 2:
        raise DataError("Choose at least two numeric features.")
    notes = []
    if len(data) > MAX_ROWS:
        notes.append(f"Used a random sample of {MAX_ROWS:,} of {len(data):,} rows to save time.")
        data = data.sample(MAX_ROWS, random_state=SEED)
    features = describe_features(data, feature_names)
    if any(feature["kind"] != "number" for feature in features):
        raise DataError("K-Means uses distance, so it needs numeric features.")
    X = prepare_inputs(data, features)
    largest_k = min(10, len(X.drop_duplicates()) - 1)
    if largest_k < 2:
        raise DataError("The rows are almost all identical, so there are no groups to find.")

    models, search = {}, []
    for step, number in enumerate(range(2, largest_k + 1)):
        if progress:
            progress(step / (largest_k - 1), f"Trying k = {number}")
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            KMeans(n_clusters=number, n_init=10, random_state=SEED),
        ).fit(X)
        sample = min(5000, len(X))  # silhouette is slow on large tables
        silhouette = silhouette_score(
            model[:-1].transform(X), model[-1].labels_, sample_size=sample, random_state=SEED
        )
        models[number] = model
        search.append(
            {
                "k": number,
                "inertia": round(float(model[-1].inertia_), 2),
                "silhouette": round(float(silhouette), 4),
            }
        )

    best_k = max(search, key=lambda row: row["silhouette"])["k"]
    chosen = k or best_k
    if chosen not in models:
        raise DataError(f"k must be between 2 and {largest_k}.")
    labels = models[chosen][-1].labels_
    info = {
        "task": "clustering",
        "target": None,
        "features": features,
        "selected_model": f"K-Means (k={chosen})",
        "k": chosen,
        "best_k": best_k,
        "silhouette": next(row["silhouette"] for row in search if row["k"] == chosen),
        "k_search": search,
        "clusters": describe_clusters(X, labels),
        "rows": len(X),
        "notes": notes,
        "scikit_learn": sklearn.__version__,
    }
    return {"model": models[chosen], "info": info, "inputs": X, "labels": labels}


def describe_clusters(X, labels):
    """Name each cluster by the two features that differ most from the average."""
    difference = (X.groupby(labels).mean() - X.mean()) / X.std()
    clusters = []
    for number, row in difference.iterrows():
        strongest = row.abs().nlargest(2)
        words = [
            f"{'high' if row[name] > 0 else 'low'} {name}"
            for name in strongest.index
            if strongest[name] > 0.3
        ]
        clusters.append(
            {
                "cluster": int(number),
                "name": ", ".join(words) or "close to average",
                "rows": int((labels == number).sum()),
                "means": {
                    name: round(float(value), 3)
                    for name, value in X[labels == number].mean().items()
                },
                "difference": {name: round(float(value), 2) for name, value in row.items()},
            }
        )
    return clusters


# ---------- Predicting and saving ----------


def predict_table(bundle, data):
    """Predict every row. Returns new columns that can be added to the table."""
    model, info = bundle["model"], bundle["info"]
    inputs = prepare_inputs(data, info["features"])
    predicted = model.predict(inputs)
    if info["task"] == "clustering":
        names = [info["clusters"][number]["name"] for number in predicted]
        return pd.DataFrame({"cluster": predicted, "cluster_name": names}, index=data.index)
    result = pd.DataFrame({f"predicted_{info['target']}": predicted}, index=data.index)
    if info["task"] == "classification":
        result["confidence"] = model.predict_proba(inputs).max(axis=1).round(4)
    return result


def check_row(info, row):
    """Compare one record with the training data. Returns errors and warnings."""
    errors, warnings = [], []
    known = {feature["name"]: feature for feature in info["features"]}
    errors += [{"field": name, "message": "Unknown field"} for name in row if name not in known]
    for name, feature in known.items():
        if name not in row:
            errors.append({"field": name, "message": "Field required (use null if unknown)"})
            continue
        value = row[name]
        if value is None:
            warnings.append(f"{name} is missing, so a typical value was used")
        elif feature["kind"] == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append({"field": name, "message": "Input should be a number"})
            elif not feature["min"] <= value <= feature["max"]:
                warnings.append(
                    f"{name} is outside the training range "
                    f"({feature['min']:g} to {feature['max']:g})"
                )
        elif not isinstance(value, str):
            errors.append({"field": name, "message": "Input should be text"})
        elif value not in feature["choices"]:
            warnings.append(f"{name} has a value that was not in the training data")
    return errors, warnings


def model_file(task):
    """Return where the API looks for a model trained on your own data."""
    return MODELS_DIR / f"custom_{task}.joblib"


def save_bundle(bundle, file):
    """Save only what is needed to predict, not the data used for charts."""
    joblib.dump({"model": bundle["model"], "info": bundle["info"]}, file, compress=3)
