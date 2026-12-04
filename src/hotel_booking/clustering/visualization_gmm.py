
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.decomposition import PCA


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "gmm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_model_metrics(results):

    metrics = [
        ("silhouette", "Silhouette Score"),
        ("davies_bouldin", "Davies-Bouldin Index"),
        ("calinski_harabasz", "Calinski-Harabasz Index"),
        ("AIC", "AIC"),
        ("BIC", "BIC")
    ]

    for column, title in metrics:

        plt.figure(figsize=(10, 6))

        for covariance in results["covariance_type"].unique():

            subset = results[
                results["covariance_type"] == covariance
            ].sort_values("n_components")

            plt.plot(
                subset["n_components"],
                subset[column],
                marker="o",
                label=covariance
            )

        plt.xlabel("Number of Components")
        plt.ylabel(title)
        plt.title(f"GMM: {title} Comparison")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            OUTPUT_DIR / f"{column}_comparison.png",
            bbox_inches="tight"
        )
        plt.close()


def plot_clusters(X_scaled, model):

    labels = model.predict(X_scaled)

    # Reduce features to 2D for visualization
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_scaled)

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=labels,
        cmap="tab10",
        alpha=0.6
    )

    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title("GMM Clusters (PCA Visualization)")
    plt.colorbar(scatter, label="Cluster")

    plt.savefig(
        OUTPUT_DIR / "gmm_clusters_pca.png",
        bbox_inches="tight"
    )
    plt.close()


def plot_cluster_sizes(labels):

    unique, counts = np.unique(labels, return_counts=True)

    plt.figure(figsize=(8, 5))
    plt.bar(unique, counts)

    plt.xlabel("Cluster")
    plt.ylabel("Number of Bookings")
    plt.title("GMM Cluster Size Distribution")

    plt.savefig(
        OUTPUT_DIR / "gmm_cluster_sizes.png",
        bbox_inches="tight"
    )
    plt.close()
