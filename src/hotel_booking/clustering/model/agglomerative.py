"""Fixed-k Agglomerative experiments on raw and PCA feature spaces."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from hotel_booking.clustering.config import K_CANDIDATES, K_RANGE, LINKAGES, SEED


def metrics(X, labels, *, sample_size=None, random_state=SEED):
    n = len(np.unique(labels))
    if n < 2 or n >= len(labels):
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    sil_kwargs = {}
    if sample_size is not None and len(labels) > sample_size:
        sil_kwargs = {"sample_size": int(sample_size), "random_state": random_state}
    return dict(
        silhouette=float(silhouette_score(X, labels, **sil_kwargs)),
        davies_bouldin=float(davies_bouldin_score(X, labels)),
        calinski_harabasz=float(calinski_harabasz_score(X, labels)),
    )


def size_stats(labels):
    _, counts = np.unique(labels, return_counts=True)
    return dict(
        n_clusters=len(counts),
        min_size=int(counts.min()),
        max_size=int(counts.max()),
        n_singletons=int((counts == 1).sum()),
        pct_in_largest=round(100 * counts.max() / counts.sum(), 2),
    )


def run_grid(spaces, X_common, *, val_spaces=None, X_val_common=None, val_sample_size=3000):
    rows, trees = [], {}
    for space, Z in spaces.items():
        condensed = pdist(Z, metric="euclidean")
        for method in LINKAGES:
            tree = linkage(Z, method=method, metric="euclidean")
            trees[(space, method)] = tree
            coph = (
                cophenet(tree, condensed)[0]
                if np.ptp(condensed) > 0 and np.ptp(tree[:, 2]) > 0
                else np.nan
            )
            for k in K_RANGE:
                labels = fcluster(tree, t=k, criterion="maxclust")
                row = dict(
                    space=space,
                    dimensions=Z.shape[1],
                    linkage=method,
                    requested_k=k,
                    cophenetic_correlation=coph,
                )
                row.update(size_stats(labels))
                train_metrics = metrics(X_common, labels)
                row["sample_silhouette"] = train_metrics["silhouette"]
                if val_spaces is not None and X_val_common is not None:
                    assign_val = nearest_centroid_assigner(Z, labels)
                    val_labels = assign_val(val_spaces[space])
                    val_metrics = metrics(X_val_common, val_labels, sample_size=val_sample_size)
                    row.update(val_metrics)
                    row["val_silhouette"] = val_metrics["silhouette"]
                    row["silhouette_in_clustering_space"] = metrics(
                        val_spaces[space], val_labels, sample_size=val_sample_size
                    )["silhouette"]
                else:
                    row.update(train_metrics)
                    row["silhouette_in_clustering_space"] = metrics(Z, labels)["silhouette"]
                rows.append(row)
    return pd.DataFrame(rows), trees


def shortlist(results):
    subset = results[results.requested_k.isin(K_CANDIDATES)].dropna(subset=["silhouette"])
    if subset.empty:
        return subset
    return subset.loc[subset.groupby(["space", "linkage"]).silhouette.idxmax()]


def nearest_centroid_assigner(Z_train, labels):
    """Approximate out-of-sample assignment; SciPy hierarchy has no predict()."""
    ids = np.unique(labels)
    centers = np.vstack([Z_train[labels == c].mean(axis=0) for c in ids])

    def assign(Z_new):
        d = ((np.asarray(Z_new)[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        return ids[np.argmin(d, axis=1)]

    return assign
