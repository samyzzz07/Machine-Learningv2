"""Visualize K-means assignments on the validation split."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.decomposition import PCA


def plot_kmeans_validation(features, labels, centers, path):
    """Save validation assignments, projected centroids, and cluster sizes."""
    if min(features.shape) >= 2:
        pca = PCA(n_components=2).fit(features)
        points = pca.transform(features)
        projected_centers = pca.transform(centers)
        x_label, y_label = "Principal component 1", "Principal component 2"
    else:
        points = np.column_stack((features[:, 0], np.zeros(len(features))))
        projected_centers = np.column_stack((centers[:, 0], np.zeros(len(centers))))
        x_label, y_label = "First preprocessed feature", ""

    counts = np.bincount(labels, minlength=len(centers))
    cluster_ids = np.arange(len(centers))
    figure = Figure(figsize=(11, 5), layout="constrained")
    FigureCanvasAgg(figure)
    scatter, sizes = figure.subplots(1, 2, width_ratios=(2, 1))
    assignments = scatter.scatter(
        points[:, 0],
        points[:, 1],
        c=labels,
        cmap="tab20",
        vmin=-0.5,
        vmax=len(centers) - 0.5,
        s=8,
        alpha=0.55,
        linewidths=0,
    )
    scatter.scatter(
        projected_centers[:, 0],
        projected_centers[:, 1],
        c=cluster_ids,
        cmap=assignments.cmap,
        norm=assignments.norm,
        marker="X",
        s=100,
        edgecolors="black",
        label="Centroids",
    )
    scatter.set(xlabel=x_label, ylabel=y_label, title="Validation assignments")
    scatter.legend(loc="best")

    sizes.bar(cluster_ids, counts, color=assignments.to_rgba(cluster_ids))
    sizes.set(xlabel="Cluster", ylabel="Bookings", title="Validation cluster sizes")
    sizes.set_xticks(cluster_ids)
    figure.suptitle(f"K-means validation (k = {len(centers)})")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
