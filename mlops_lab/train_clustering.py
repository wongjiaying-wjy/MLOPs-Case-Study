"""Train the customer segmentation model (MLOps stages: train, evaluate, save)."""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlops_lab.config import MODELS_DIR, SEED, feature_names
from mlops_lab.data import load_customers
from mlops_lab.tracking import log_run, save_model

K_VALUES = range(2, 11)


def build_model(k):
    """Scale first: K-Means uses distance, so a larger unit would dominate."""
    return make_pipeline(StandardScaler(), KMeans(n_clusters=k, n_init=10, random_state=SEED))


def level(value, low, high):
    """Turn a number into the word low, medium or high."""
    if value < low:
        return "low"
    return "high" if value > high else "medium"


def describe_cluster(cluster_id, members):
    """Summarise one cluster using its average customer."""
    income = float(members["annual_income"].mean())
    spending = float(members["spending_score"].mean())
    income_level, spending_level = level(income, 45, 80), level(spending, 40, 60)
    return {
        "cluster": cluster_id,
        "name": f"{income_level.capitalize()} income, {spending_level} spending",
        "customers": len(members),
        "mean_income": round(income, 1),
        "mean_spending": round(spending, 1),
    }


def train(data=None, output_dir=MODELS_DIR):
    """Try several values of k, then save the one with the best silhouette."""
    data = load_customers() if data is None else data
    X = data[feature_names("clustering")]

    models, search = {}, []
    for k in K_VALUES:
        model = build_model(k).fit(X)
        scaled = model[0].transform(X)
        scores = {
            "inertia": round(float(model[-1].inertia_), 2),
            "silhouette": round(float(silhouette_score(scaled, model[-1].labels_)), 4),
        }
        log_run("clustering", f"k={k}", {"k": k, "rows": len(data)}, scores)
        models[k] = model
        search.append({"k": k, **scores})

    # The silhouette score picks k. The elbow chart is a visual check of the choice.
    best = max(search, key=lambda row: row["silhouette"])
    labels = models[best["k"]].predict(X)
    clusters = [describe_cluster(i, X[labels == i]) for i in range(best["k"])]
    metrics = {
        "selected_model": f"K-Means (k={best['k']})",
        "best_k": best["k"],
        "silhouette": best["silhouette"],
        "k_search": search,
        "clusters": clusters,
    }
    save_model("clustering", models[best["k"]], metrics, output_dir)
    return metrics


if __name__ == "__main__":
    print(train())
