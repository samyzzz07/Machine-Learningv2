
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.decomposition import PCA


def plot_metrics(results, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "noise_percentage",
    ]

    for metric in metrics:
        if metric not in results.columns or not results[metric].notna().any():
            continue

        plt.figure(figsize=(9, 5))

        plt.plot(
            range(len(results)),
            results[metric],
            marker="o"
        )

        labels = [
            f"{row.min_cluster_size}/{row.min_samples}"
            for row in results.itertuples()
        ]

        plt.xticks(
            range(len(labels)),
            labels,
            rotation=45
        )

        plt.title(f"HDBSCAN {metric}")
        plt.xlabel("min_cluster_size / min_samples")
        plt.ylabel(metric)

        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}.png")
        plt.close()


def plot_cluster_sizes(labels, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = pd.Series(labels).value_counts().sort_index()

    plt.figure(figsize=(8, 5))

    counts.plot(kind="bar")

    plt.title("HDBSCAN Cluster Sizes")
    plt.xlabel("Cluster Label (-1 = Noise)")
    plt.ylabel("Number of Bookings")

    plt.tight_layout()
    plt.savefig(output_dir / "cluster_sizes.png")
    plt.close()


def plot_clusters(X, labels, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    plt.figure(figsize=(9, 6))

    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=labels,
        cmap="tab10",
        s=15
    )

    plt.title("HDBSCAN Clusters (PCA 2D)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.colorbar(scatter, label="Cluster Label")

    plt.tight_layout()
    plt.savefig(output_dir / "clusters_pca.png")
    plt.close()
