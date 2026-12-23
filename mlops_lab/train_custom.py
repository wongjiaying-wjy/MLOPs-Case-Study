"""Train on your own file, log to MLflow and save the model for the API.

Examples:
  python -m mlops_lab.train_custom regression data/samples/car_fuel_economy.csv --target mpg
  python -m mlops_lab.train_custom clustering data/samples/wine.csv
"""

import argparse
from pathlib import Path

from mlops_lab.config import TASKS
from mlops_lab.general import model_file, save_bundle, train_clusters, train_supervised
from mlops_lab.profiling import DataError, columns_by_role, describe_columns, read_table
from mlops_lab.tracking import log_run


def train_file(task, path, target=None, k=None):
    """Read a file, train, log every candidate and return the bundle."""
    data = read_table(path.name, path.read_bytes())
    print(describe_columns(data).to_string(index=False))
    numbers, categories = columns_by_role(data, "number"), columns_by_role(data, "category")
    details = {"file": path.name, "rows": len(data)}
    if task == "clustering":
        bundle = train_clusters(data, numbers, k)
        for row in bundle["info"]["k_search"]:
            scores = {"inertia": row["inertia"], "silhouette": row["silhouette"]}
            log_run("custom-clustering", f"k={row['k']}", {**details, "k": row["k"]}, scores)
        return bundle
    if target not in data.columns:
        raise DataError(f"Use --target with one of: {', '.join(data.columns)}")
    features = [name for name in numbers + categories if name != target]
    bundle = train_supervised(data, task, target, features)
    for name, scores in bundle["info"]["candidates"].items():
        log_run(f"custom-{task}", name, {**details, "model": name, "target": target}, scores)
    return bundle


def main():
    """Read the command line and train."""
    parser = argparse.ArgumentParser(description="Train a model on your own CSV or Excel file.")
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("file", type=Path)
    parser.add_argument("--target", help="column to predict (not used for clustering)")
    parser.add_argument("--k", type=int, help="number of clusters (default: best silhouette)")
    options = parser.parse_args()
    try:
        bundle = train_file(options.task, options.file, options.target, options.k)
    except (DataError, FileNotFoundError) as error:
        parser.error(str(error))
    save_bundle(bundle, model_file(options.task))
    info = bundle["info"]
    print(f"\nSelected: {info['selected_model']}")
    for name, scores in info.get("candidates", {}).items():
        print(f"  {name}: {scores}")
    print(f"Saved to {model_file(options.task)}. Restart the API to use it.")


if __name__ == "__main__":
    main()
