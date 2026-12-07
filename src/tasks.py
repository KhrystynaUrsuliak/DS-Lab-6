"""Lab 6: clustering and dimensionality reduction."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sns.set_style("whitegrid")

FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide",
    "density", "pH", "sulphates", "alcohol",
]


def load_data(red_path: str, white_path: str) -> pd.DataFrame:
    """Load both CSV files, check their schemas and add the type column."""
    frames = []
    expected = FEATURES + ["quality"]
    for path, wine_type in [(red_path, "red"), (white_path, "white")]:
        frame = pd.read_csv(path, sep=None, engine="python")
        frame.columns = frame.columns.str.strip()
        missing = set(expected) - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        frame = frame[expected].apply(pd.to_numeric, errors="coerce")
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        if frame.empty:
            raise ValueError(f"{path}: no complete numeric records")
        frame["type"] = wine_type
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def remove_outliers(df: pd.DataFrame, features: pd.Index) -> pd.DataFrame:
    """Remove rows outside the 1.5-IQR bounds of any selected feature."""
    columns = list(features.columns) if isinstance(features, pd.DataFrame) else list(features)
    if not columns:
        return df.copy()
    values = df[columns]
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = values.ge(lower, axis="columns") & values.le(upper, axis="columns")
    return df.loc[mask.all(axis=1)].copy()


def encode_categorical_variables(data: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode type without modifying the original data."""
    if "type" not in data.columns:
        return data.copy()
    return pd.get_dummies(data, columns=["type"], dtype=int)


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame | None = None):
    """Standardize features; optionally transform test data with the same scaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    if X_test is None:
        return X_train_scaled
    return X_train_scaled, scaler.transform(X_test)


def apply_pca(X: pd.DataFrame) -> np.ndarray:
    """Standardize features and project them onto two principal components."""
    X_scaled = scale_features(X)
    return PCA(n_components=2, svd_solver="full").fit_transform(X_scaled)


def find_optimal_clusters(X_pca: np.ndarray, min_clusters: int = 2,
                          max_clusters: int = 10) -> dict:
    """Evaluate K-means candidates using the full-data silhouette coefficient."""
    X_pca = np.asarray(X_pca, dtype=float)
    if X_pca.ndim != 2 or X_pca.shape[1] != 2:
        raise ValueError("Expected a two-column PCA matrix.")
    upper = min(max_clusters, len(X_pca) - 1, len(np.unique(X_pca, axis=0)))
    if min_clusters < 2 or upper < min_clusters:
        raise ValueError("Not enough distinct observations for silhouette analysis.")

    scores = {}
    best_labels = None
    best_k = None
    best_score = -np.inf
    # Bound temporary distance-matrix memory and avoid CPU oversubscription.
    with threadpool_limits(limits=1), config_context(working_memory=64):
        for k in range(min_clusters, upper + 1):
            labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_pca)
            if not 2 <= len(np.unique(labels)) < len(X_pca):
                continue
            score = float(silhouette_score(X_pca, labels))
            scores[k] = score
            if score > best_score:
                best_score = score
                best_labels = labels
                best_k = k
    if best_labels is None:
        raise ValueError("No valid clustering was found.")
    return {
        "labels": best_labels,
        "silhouette_score": best_score,
        "n_clusters": best_k,
        "silhouette_scores": scores,
    }


def perform_clustering(X_pca: np.ndarray) -> dict:
    """Fit K-means and select the cluster count with the highest silhouette score."""
    return find_optimal_clusters(X_pca)


def main():
    root = Path(__file__).resolve().parents[1]
    data = load_data(root / "winequality-red.csv", root / "winequality-white.csv")
    print(f"Original observations: {len(data)}")
    print(data["type"].value_counts().to_string())

    data = remove_outliers(data, FEATURES)
    print(f"Observations after IQR filtering: {len(data)}")
    data = encode_categorical_variables(data)
    # Quality is excluded so that the clustering remains unsupervised.
    X_features = data.drop(columns=["quality"])
    X_pca = apply_pca(X_features)
    results = perform_clustering(X_pca)

    print(f"PCA shape: {X_pca.shape}")
    print("\nClustering Results:")
    for k, score in results["silhouette_scores"].items():
        print(f"k={k}: {score:.4f}")
    print(f"Optimal number of clusters: {results['n_clusters']}")
    print(f"Silhouette coefficient: {results['silhouette_score']:.4f}")
    print(pd.Series(results["labels"], name="Cluster").value_counts().sort_index().to_string())

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1],
                    hue=results["labels"].astype(str), palette="viridis", ax=ax,
                    alpha=0.7, s=24)
    ax.set(title="K-means Clustering", xlabel="Principal Component 1",
           ylabel="Principal Component 2")
    fig.tight_layout()
    fig.savefig(root / "clusters.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    scores = results["silhouette_scores"]
    ax2.plot(list(scores), list(scores.values()), marker="o")
    ax2.axvline(results["n_clusters"], linestyle="--", label="Optimal k")
    ax2.set(title="Silhouette Scores by Cluster Count", xlabel="Number of clusters",
            ylabel="Silhouette coefficient", xticks=list(scores))
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(root / "silhouette_scores.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
