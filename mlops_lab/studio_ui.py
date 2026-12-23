"""Pages for your own data: choose data, explore, train, predict.

One set of functions serves all three tasks. Uploaded data stays in the memory of
the browser session. It is not written to disk.
"""

import hashlib
import io

import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from mlops_lab import charts
from mlops_lab.config import DATA_DIR
from mlops_lab.eda_ui import show_eda
from mlops_lab.general import (
    BASELINE,
    MAX_CLASSES,
    build_models,
    model_file,
    predict_table,
    save_bundle,
    train_clusters,
    train_supervised,
)
from mlops_lab.profiling import DataError, columns_by_role, read_table

SAMPLES = {
    "regression": {
        "Car fuel economy": ("samples/car_fuel_economy.csv", "mpg"),
        "California housing": ("california_housing.csv", "MedHouseVal"),
    },
    "classification": {"Penguins": ("samples/penguins.csv", "species")},
    "clustering": {
        "Wine chemistry": ("samples/wine.csv", None),
        "Customers": ("customers.csv", None),
    },
}
UPLOAD = "Upload my own file"


def show_studio(task):
    """Draw the whole page for one task."""
    # Keys that start with "studio_" are kept when the user visits another page.
    key = f"studio_{task}"
    name, data = choose_data(task, key)
    if data is None:
        return
    choice = choose_columns(task, data, name, key)
    if choice is None:
        return
    data, target, features = choice
    signature = (name, len(data), target, tuple(features))

    explore, train, predict = st.tabs(
        ["1. Explore data (EDA)", "2. Train", "3. Predict"], key=f"tabs_{task}"
    )
    with explore:
        show_eda(data, f"{key}_{name}", target)
    with train:
        show_training(task, data, target, features, signature, key)
    with predict:
        saved_signature, bundle = st.session_state.get(f"{key}_result", (None, None))
        if bundle is None:
            st.info("Train a model first, in step 2.")
        elif saved_signature != signature:
            st.info("The data or columns have changed. Train again in step 2.")
        else:
            show_prediction(task, bundle, name, key)


# ---------- Step 0: data and columns ----------


@st.cache_data
def load_sample(path):
    """Read an included dataset."""
    file = DATA_DIR / path
    return read_table(file.name, file.read_bytes())


def choose_data(task, key):
    """Return the name and table of a sample or an uploaded file."""
    source = st.radio(
        "Dataset", [UPLOAD, *SAMPLES[task]], index=1, horizontal=True, key=f"{key}_source"
    )
    if source != UPLOAD:
        path = SAMPLES[task][source][0]
        st.download_button(
            "Download this sample to see the expected format",
            (DATA_DIR / path).read_bytes(),
            path.split("/")[-1],
            "text/csv",
            key=f"get_{task}",
        )
        return source, load_sample(path)

    file = st.file_uploader(
        "CSV or Excel file: column names in the first row, one row per example",
        type=["csv", "xlsx"],
        key=f"file_{task}",
    )
    if file is not None:
        raw = file.getvalue()
        fingerprint = hashlib.sha256(raw).hexdigest()[:8]
        if st.session_state.get(f"{key}_upload", ("",))[0] != f"{file.name} {fingerprint}":
            try:
                table = read_table(file.name, raw)
            except DataError as error:
                st.error(str(error))
                return "", None
            st.session_state[f"{key}_upload"] = (f"{file.name} {fingerprint}", table)
    name, table = st.session_state.get(f"{key}_upload", ("", None))
    if table is None:
        st.info(
            "Upload a file to begin. Do not upload personal or confidential data to a public app."
        )
    elif file is None:
        st.caption(f"Using the file you uploaded earlier: {name.rsplit(' ', 1)[0]}")
    return name, table


def possible_targets(task, data):
    """List the columns that make sense as a target."""
    numbers = columns_by_role(data, "number")
    if task == "regression":
        return numbers
    few_values = [name for name in numbers if data[name].nunique() <= MAX_CLASSES]
    return [name for name in data.columns if name in columns_by_role(data, "category") + few_values]


def choose_columns(task, data, name, key):
    """Let the user pick the target and the features."""
    numbers, categories = columns_by_role(data, "number"), columns_by_role(data, "category")
    target = None
    with st.container(border=True):
        if task != "clustering":
            targets = possible_targets(task, data)
            if not targets:
                kind = "numeric column" if task == "regression" else "column with 2 to 20 classes"
                st.error(f"This table has no {kind} to predict. Try another project type.")
                return None
            suggested = SAMPLES[task].get(name, ("", targets[-1]))[1]
            target = st.selectbox(
                "Target: what do you want to predict?",
                targets,
                targets.index(suggested),
                key=f"{key}_{name}_target",
            )
            if task == "regression" and data[target].nunique() <= 10:
                st.warning(
                    f"{target} has only {data[target].nunique()} different values. "
                    "Classification may suit it better."
                )
        usable = [
            n for n in (numbers if task == "clustering" else numbers + categories) if n != target
        ]
        if len(usable) < (2 if task == "clustering" else 1):
            st.error("This table does not have enough usable columns for this project type.")
            return None
        features = st.multiselect(
            "Features: which columns may the model use?",
            usable,
            default=usable,
            key=f"{key}_{name}_{target}_features",
        )
        duplicates = int(data.duplicated().sum())
        if duplicates and st.toggle(
            f"Remove {duplicates} duplicate rows", key=f"{key}_{name}_duplicates"
        ):
            data = data.drop_duplicates().reset_index(drop=True)
    return data, target, features


# ---------- Step 2: train ----------


def show_training(task, data, target, features, signature, key):
    """Show the settings, train when asked and show the results."""
    settings = cluster_settings(key) if task == "clustering" else model_settings(task, key)
    if st.button("Train", type="primary", key=f"train_{task}"):
        bar = st.progress(0.0, "Starting")
        try:
            if task == "clustering":
                bundle = train_clusters(data, features, progress=bar.progress, **settings)
            else:
                bundle = train_supervised(
                    data, task, target, features, progress=bar.progress, **settings
                )
        except DataError as error:
            bar.empty()
            st.error(str(error))
            return
        st.session_state[f"{key}_result"] = (signature, bundle)
        remember_run(task, signature, settings, bundle["info"], key)
        # Rerun the page, so the Predict step can use the new model.
        st.rerun()

    saved_signature, bundle = st.session_state.get(f"{key}_result", (None, None))
    if bundle is None or saved_signature != signature:
        st.info("Choose the settings, then press Train.")
    else:
        for note in bundle["info"]["notes"]:
            st.warning(note)
        (show_clusters if task == "clustering" else show_scores)(bundle, key)
        offer_download(task, bundle)
    show_history(key)


def model_settings(task, key):
    """Settings for regression and classification."""
    names = [name for name in build_models(task) if name != BASELINE]
    models = st.multiselect("Models to compare", names, default=names, key=f"{key}_models")
    cells = st.columns(4)
    test = cells[0].slider(
        "Test data (%)",
        10,
        40,
        20,
        5,
        key=f"{key}_test",
        help="Rows kept aside for the final check",
    )
    folds = cells[1].slider(
        "Cross-validation folds",
        3,
        8,
        5,
        key=f"{key}_folds",
        help="More folds: steadier score, slower training",
    )
    trees = cells[2].slider(
        "Number of trees",
        20,
        300,
        100,
        20,
        key=f"{key}_trees",
        help="For Random Forest and Gradient Boosting",
    )
    depth = cells[3].slider(
        "Largest tree depth (0 = no limit)",
        0,
        20,
        0,
        key=f"{key}_depth",
        help="Small values give simpler trees and less overfitting",
    )
    return {
        "models": models,
        "test_size": test / 100,
        "folds": folds,
        "trees": trees,
        "max_depth": depth or None,
    }


def cluster_settings(key):
    """Settings for clustering."""
    automatic = st.toggle("Choose k automatically (best silhouette)", value=True, key=f"{key}_auto")
    k = st.slider("Number of clusters (k)", 2, 10, 3, key=f"{key}_k", disabled=automatic)
    return {"k": None if automatic else k}


def show_scores(bundle, key):
    """Show the comparison, the errors and the feature importance."""
    info, test = bundle["info"], bundle["test"]
    if info["beats_baseline"]:
        st.success(f"Selected model: {info['selected_model']}")
    else:
        st.warning(
            "No model beats the baseline, which ignores the features. "
            "These features may not predict this target."
        )
    metrics = list(next(iter(info["candidates"].values())))
    metric = st.segmented_control("Metric", metrics, default=metrics[0], key=f"{key}_metric")
    st.plotly_chart(
        charts.compare_models(info["candidates"], metric or metrics[0], info["selected_model"])
    )
    st.dataframe(pd.DataFrame(info["candidates"]).T)
    st.caption(
        f"The {metrics[0]} score comes from cross-validation on the training data and "
        f"chooses the model. The others use {info['test_rows']:,} unseen test rows. "
        + (
            "Lower is better, except for r2."
            if info["task"] == "regression"
            else "Higher is better. Precision, recall and F1 are averages over the classes."
        )
    )

    left, right = st.columns(2)
    names = list(info["candidates"])
    shown = left.selectbox(
        "Look at the predictions of", names, names.index(info["selected_model"]), key=f"{key}_shown"
    )
    predicted = test["predictions"][shown]
    if info["task"] == "regression":
        left.plotly_chart(charts.actual_against_predicted(test["actual"], predicted, shown))
    else:
        matrix = confusion_matrix(test["actual"], predicted, labels=info["classes"])
        left.plotly_chart(charts.confusion(matrix, info["classes"]))
    right.plotly_chart(charts.importance_bars(bundle["importance"]))
    right.caption(f"For {info['selected_model']}. A value near 0 means the model hardly uses it.")


def show_clusters(bundle, key):
    """Show how k was chosen and what the clusters look like."""
    info, X = bundle["info"], bundle["inputs"]
    st.success(f"{info['selected_model']}, silhouette {info['silhouette']:.2f}")
    if info["silhouette"] < 0.25:
        st.warning("The clusters overlap a lot. Try fewer features, or another k.")
    search = pd.DataFrame(info["k_search"])
    left, right = st.columns(2)
    left.plotly_chart(charts.search_line(search, "inertia", "Elbow method", info["k"]))
    right.plotly_chart(charts.search_line(search, "silhouette", "Silhouette score", info["k"]))

    names = list(X.columns)
    cells = st.columns(3)
    x = cells[0].selectbox("Horizontal (x)", names, 0, key=f"{key}_cx_{len(names)}_{names[0]}")
    y = cells[1].selectbox("Vertical (y)", names, 1, key=f"{key}_cy_{len(names)}_{names[0]}")
    shown = cells[2].selectbox("Highlight cluster", range(info["k"]), key=f"{key}_ch_{info['k']}")
    if x == y:
        st.info("Choose two different columns.")
    else:
        st.plotly_chart(charts.cluster_scatter(X, bundle["labels"], x, y, shown))
    st.plotly_chart(charts.cluster_profile(info["clusters"]))
    st.write("**Average of each cluster**")
    st.dataframe(
        pd.DataFrame(
            [
                {"cluster": c["cluster"], "description": c["name"], "rows": c["rows"], **c["means"]}
                for c in info["clusters"]
            ]
        ),
        hide_index=True,
    )


def remember_run(task, signature, settings, info, key):
    """Keep a short history, like a small MLflow."""
    name, rows, target, features = signature
    run = {
        "data": name,
        "rows": rows,
        "target": target,
        "features": len(features),
        "selected": info["selected_model"],
    }
    if task == "clustering":
        run["silhouette"] = info["silhouette"]
    else:
        run |= {
            "trees": settings["trees"],
            "max depth": settings["max_depth"] or "no limit",
            **info["candidates"][info["selected_model"]],
        }
    st.session_state.setdefault(f"{key}_history", []).append(run)


def show_history(key):
    """List every training run of this session."""
    runs = st.session_state.get(f"{key}_history")
    if runs:
        with st.expander(f"Experiment history ({len(runs)} runs)"):
            table = pd.DataFrame(runs)
            table.insert(0, "run", range(1, len(runs) + 1))
            st.dataframe(table.iloc[::-1].astype({"target": str}), hide_index=True)
            st.caption(
                "This list disappears when you close the page. "
                "Use mlops_lab/train_custom.py to keep runs in MLflow."
            )


def offer_download(task, bundle):
    """Let the user take the model to the API."""
    buffer = io.BytesIO()
    save_bundle(bundle, buffer)
    file_name = model_file(task).name
    st.download_button(
        "Download the trained model", buffer.getvalue(), file_name, key=f"model_{task}"
    )
    st.caption(
        f"To serve it, put the file in `models/`, restart the API and send requests to "
        f"`/predict/custom/{task}`."
    )


# ---------- Step 3: predict ----------


@st.fragment
def show_prediction(task, bundle, name, key):
    """Predict one row live, or a whole file."""
    mode = st.segmented_control(
        "Predict", ["One row", "Many rows"], default="One row", key=f"{key}_mode"
    )
    if mode == "Many rows":
        predict_file(task, bundle, key)
        return
    row = input_controls(bundle["info"]["features"], f"{key}_{name}")
    result = predict_table(bundle, pd.DataFrame([row])).iloc[0]
    if task == "clustering":
        show_new_member(bundle, row, result, key)
        return
    target = bundle["info"]["target"]
    if task == "regression":
        st.metric(f"Predicted {target}", f"{result.iloc[0]:,.4g}")
    else:
        left, right = st.columns(2)
        left.metric(f"Predicted {target}", str(result.iloc[0]))
        right.metric("Confidence", f"{result['confidence']:.0%}")
    show_what_if(bundle, row, key)


def input_controls(features, key):
    """Create a slider for each number and a list for each category."""
    row = {}
    columns = st.columns(3)
    for i, feature in enumerate(features):
        place, label = columns[i % 3], feature["name"]
        control_key = f"{key}_input_{label}"
        if feature["kind"] == "category":
            row[label] = place.selectbox(label, feature["choices"], key=control_key)
        elif feature["min"] == feature["max"]:
            row[label] = feature["min"]
        elif feature["whole"]:
            row[label] = place.slider(
                label,
                int(feature["min"]),
                int(feature["max"]),
                round(feature["default"]),
                key=control_key,
            )
        else:
            row[label] = place.slider(
                label,
                feature["min"],
                feature["max"],
                feature["default"],
                step=(feature["max"] - feature["min"]) / 200,
                format="%.4g",
                key=control_key,
            )
    return row


def show_what_if(bundle, row, key):
    """Change one input and keep the others fixed."""
    info, model = bundle["info"], bundle["model"]
    left, right = st.columns(2)
    features = {feature["name"]: feature for feature in info["features"]}
    name = left.selectbox("What if I change", list(features), key=f"{key}_what_{len(features)}")
    feature = features[name]
    if feature["kind"] == "category":
        values = feature["choices"]
    else:
        width = feature["max"] - feature["min"]
        values = [feature["min"] + width * step / 40 for step in range(41)]
    table = pd.DataFrame([{**row, name: value} for value in values])
    if info["task"] == "regression":
        outputs, output_name = predict_table(bundle, table).iloc[:, 0], info["target"]
    else:
        chosen = right.selectbox(
            "Show the probability of", info["classes"], key=f"{key}_class_{len(info['classes'])}"
        )
        outputs = model.predict_proba(table)[:, info["classes"].index(chosen)]
        output_name = f"Probability of {chosen}"
    st.plotly_chart(
        charts.what_if(values, outputs, row[name], name, output_name, info["target_range"])
    )
    st.caption("This shows what the model learned, not proof of cause and effect.")


def show_new_member(bundle, row, result, key):
    """Show which cluster a new row joins."""
    st.metric(f"Cluster {result['cluster']}", result["cluster_name"])
    names = list(row)
    left, right = st.columns(2)
    x = left.selectbox("Horizontal (x)", names, 0, key=f"{key}_px_{len(names)}_{names[0]}")
    y = right.selectbox("Vertical (y)", names, 1, key=f"{key}_py_{len(names)}_{names[0]}")
    if x == y:
        st.info("Choose two different columns.")
        return
    st.plotly_chart(
        charts.cluster_scatter(
            bundle["inputs"], bundle["labels"], x, y, result["cluster"], new_point=row
        )
    )


def predict_file(task, bundle, key):
    """Predict every row of a file and offer the result as CSV."""
    names = [feature["name"] for feature in bundle["info"]["features"]]
    st.write(f"Upload a file with these columns: {', '.join(names)}. Extra columns are kept.")
    if task == "clustering":
        labelled = bundle["inputs"].assign(cluster=bundle["labels"])
        st.download_button(
            "Download the training rows with their cluster",
            labelled.to_csv(index=False),
            "clusters.csv",
            "text/csv",
            key=f"labels_{task}",
        )
    else:
        template = pd.DataFrame(
            [
                {
                    f["name"]: f.get("default", f.get("choices", [""])[0])
                    for f in bundle["info"]["features"]
                }
            ]
        )
        st.download_button(
            "Download a template",
            template.to_csv(index=False),
            "template.csv",
            "text/csv",
            key=f"template_{task}",
        )
    file = st.file_uploader("CSV or Excel file", type=["csv", "xlsx"], key=f"batch_{task}")
    if file is None:
        return
    try:
        table = read_table(file.name, file.getvalue(), min_rows=1)
        result = pd.concat([table, predict_table(bundle, table)], axis=1)
    except DataError as error:
        st.error(str(error))
        return
    st.dataframe(result.head(500), hide_index=True)
    st.download_button(
        f"Download {len(result):,} predictions",
        result.to_csv(index=False),
        "predictions.csv",
        "text/csv",
        key=f"predictions_{task}",
    )
