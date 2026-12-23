"""Train all three models: python -m mlops_lab.train_all"""

import json

from mlops_lab import train_classification, train_clustering, train_regression


def main():
    """Run each training script and print its results."""
    for module in (train_regression, train_classification, train_clustering):
        print(f"\n=== {module.__name__} ===")
        print(json.dumps(module.train(), indent=2))


if __name__ == "__main__":
    main()
