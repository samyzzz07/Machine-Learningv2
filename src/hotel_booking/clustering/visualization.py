"""All visualization functions are kept in this file."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA


def plot_pca_variance(cumulative, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(cumulative) + 1), cumulative, marker="o", ms=3)
    plt.axhline(0.90, ls="--", label="90%")
    plt.axhline(0.95, ls="--", label="95%")
    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA cumulative explained variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / "pca_cumulative_variance.png", dpi=160)
    plt.close()


def plot_metrics(results, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("silhouette", "Silhouette (higher is better)"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)"),
        ("calinski_harabasz", "Calinski-Harabasz (higher is better)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, (metric, title) in zip(axes, metrics):
        for (space, link), g in results.groupby(["space", "linkage"]):
            g = g.sort_values("requested_k")
            ax.plot(g.requested_k, g[metric], marker="o", ms=3, label=f"{space}/{link}")
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "agglomerative_metrics.png", dpi=160)
    plt.close(fig)


def plot_thresholds(results, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(results.similarity_threshold, results.n_clusters, marker="o")
    plt.xlabel("Similarity threshold")
    plt.ylabel("Number of clusters")
    plt.title("Spearman threshold experiment")
    plt.tight_layout()
    plt.savefig(folder / "spearman_thresholds.png", dpi=160)
    plt.close()


def plot_dendrogram(tree, path, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    dendrogram(tree, truncate_mode="lastp", p=30, no_labels=True)
    plt.title(title)
    plt.xlabel("Merged observations / clusters")
    plt.ylabel("Linkage distance")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_clusters_2d(X, labels, path, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = PCA(n_components=2, random_state=42).fit_transform(X)
    plt.figure(figsize=(7, 5))
    sc = plt.scatter(points[:, 0], points[:, 1], c=labels, s=8, alpha=0.65)
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title(title)
    plt.colorbar(sc, label="Cluster")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
