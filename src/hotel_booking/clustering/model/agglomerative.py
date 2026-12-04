"""Fixed-k Agglomerative experiments on raw and PCA feature spaces."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from hotel_booking.clustering.config import K_CANDIDATES, K_RANGE, LINKAGES


def metrics(X, labels):
    n = len(np.unique(labels))
    if n < 2 or n >= len(labels):
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    return dict(
        silhouette=silhouette_score(X, labels),
        davies_bouldin=davies_bouldin_score(X, labels),
        calinski_harabasz=calinski_harabasz_score(X, labels),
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


def run_grid(spaces, X_common):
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
                row.update(metrics(X_common, labels))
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
