
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def default_min_cluster_sizes(n_samples, fractions=(0.04, 0.06, 0.08, 0.12), floor=50):
    """Scale min_cluster_size proportionally to dataset size to prevent micro-cluster explosion."""
    sizes = sorted({max(int(floor), int(round(n_samples * frac))) for frac in fractions})
    return tuple(s for s in sizes if s < n_samples) or (max(2, n_samples // 10),)


def run_hdbscan_experiments(
    X,
    min_cluster_sizes=None,
    min_samples_values=(15, 30, 60),
    cluster_selection_epsilon=0.0,
    cluster_selection_method="eom",
):
    if min_cluster_sizes is None:
        min_cluster_sizes = default_min_cluster_sizes(len(X))

    results = []
    models = {}

    for min_size in min_cluster_sizes:
        for min_samples in min_samples_values:
            effective_min_samples = min(int(min_samples), int(min_size))
            print(
                f"Testing min_cluster_size={min_size}, "
                f"min_samples={effective_min_samples}"
            )

            model = HDBSCAN(
                min_cluster_size=int(min_size),
                min_samples=effective_min_samples,
                metric="euclidean",
                cluster_selection_epsilon=cluster_selection_epsilon,
                cluster_selection_method=cluster_selection_method,
                store_centers="centroid",
                copy=True,
            )

            labels = model.fit_predict(X)

            # Exclude noise for standard clustering metrics
            valid_mask = labels != -1

            X_valid = X[valid_mask]
            labels_valid = labels[valid_mask]

            n_clusters = len(np.unique(labels_valid))
            noise_percentage = np.mean(labels == -1) * 100

            silhouette = np.nan
            db_score = np.nan
            ch_score = np.nan

            if n_clusters >= 2 and len(X_valid) > n_clusters:
                silhouette = silhouette_score(
                    X_valid,
                    labels_valid,
                    sample_size=min(5000, len(X_valid)),
                    random_state=42,
                )

                db_score = davies_bouldin_score(
                    X_valid,
                    labels_valid,
                )

                ch_score = calinski_harabasz_score(
                    X_valid,
                    labels_valid,
                )

            results.append(
                {
                    "min_cluster_size": int(min_size),
                    "min_samples": effective_min_samples,
                    "n_clusters": n_clusters,
                    "noise_percentage": noise_percentage,
                    "silhouette": silhouette,
                    "davies_bouldin": db_score,
                    "calinski_harabasz": ch_score,
                }
            )

            models[(int(min_size), effective_min_samples)] = {
                "model": model,
                "labels": labels,
            }

    results_df = pd.DataFrame(results)

    return results_df, models
