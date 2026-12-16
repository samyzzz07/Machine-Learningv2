# aashan paper bashmohandes Nezar
"""Paper-inspired clustering experiment and stability/interpretation checks.

Spearman + average linkage + threshold cuts are an additional clustering
method, not a validation metric. ARI/AMI compare its partition with the
raw/PCA partitions. Medoids adapt the paper's representative-selection idea:
the paper's historical test-failure coverage criterion does not transfer
directly to hotel bookings.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hotel_booking.clustering.config import COL_ADR, COL_CANCEL, COL_TIME, THRESHOLDS
from hotel_booking.clustering.model.agglomerative import size_stats
from hotel_booking.clustering.preprocessing.pca_clusters import fit_pca_spaces, transform_future
from hotel_booking.evaluation.representativeness import (
    evaluate_representativeness as evaluate_representativeness,
)
from hotel_booking.evaluation.representativeness import (
    select_cluster_medoids,
)


def spearman_condensed(X):
    ranks = rankdata(np.asarray(X, dtype=float), axis=1)
    distances = pdist(ranks, metric="correlation")
    return np.clip(np.nan_to_num(distances, nan=1.0, posinf=2.0), 0.0, 2.0)


def paper_threshold_experiment(X):
    scaler = MinMaxScaler()
    Xm = scaler.fit_transform(X)
    condensed = spearman_condensed(Xm)
    tree = linkage(condensed, method="average")
    distances = squareform(condensed)
    rows, labels_by_theta = [], {}
    for theta in THRESHOLDS:
        labels = fcluster(tree, t=1 - theta, criterion="distance")
        labels_by_theta[theta] = labels
        row = {"similarity_threshold": theta, "distance_cut": 1 - theta}
        row.update(size_stats(labels))
        row["silhouette_spearman"] = (
            float(silhouette_score(distances, labels, metric="precomputed"))
            if 2 <= len(np.unique(labels)) < len(labels)
            else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows), labels_by_theta, tree, scaler


def agreement(partitions):
    names = list(partitions)
    ari = pd.DataFrame(index=names, columns=names, dtype=float)
    ami = ari.copy()
    for a in names:
        for b in names:
            ari.loc[a, b] = adjusted_rand_score(partitions[a], partitions[b])
            ami.loc[a, b] = adjusted_mutual_info_score(partitions[a], partitions[b])
    return ari, ami


def medoids(X, labels, metric="euclidean", *, noise_label=-1):
    """Select one deterministic training medoid position per non-noise cluster."""
    selection = select_cluster_medoids(
        X,
        labels,
        metric=metric,
        noise_label=noise_label,
    )
    return {cid: rec.train_pos for cid, rec in selection.medoids.items()}


def spearman_medoid_assigner(X_scaled, labels):
    medoid_idx = medoids(X_scaled, labels, metric="spearman")
    ids = np.array(sorted(medoid_idx))
    M = X_scaled[[medoid_idx[c] for c in ids]]

    def normalize(A):
        R = rankdata(A, axis=1)
        R -= R.mean(axis=1, keepdims=True)
        return R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)

    Mr = normalize(M)

    def assign(X_new):
        return ids[np.argmax(normalize(X_new) @ Mr.T, axis=1)]

    return assign


def temporal_generalisation(
    X,
    meta,
    kind="ward_raw",
    k=5,
    threshold=0.8,
    train_fraction=0.5,
    n_cycles=5,
    fit_size=1000,
    seed=42,
):
    """Train on earlier BookingDate rows, assign later cycles.

    For Ward models, future assignment is nearest training-cluster centroid.
    For Spearman, it is assignment to the most similar training medoid.
    These are explicit approximations because hierarchical clustering has no
    native out-of-sample predict method.
    """
    order = np.argsort(pd.to_datetime(meta[COL_TIME]).values, kind="stable")
    split = int(len(order) * train_fraction)
    past, future = order[:split], order[split:]
    rng = np.random.default_rng(seed)
    fit_idx = rng.choice(past, min(fit_size, len(past)), replace=False)
    Xfit = X[fit_idx]

    if kind in ("ward_raw", "ward_pca95"):
        spaces, pca_models, _ = fit_pca_spaces(Xfit)
        space = "raw" if kind == "ward_raw" else "pca95"
        Zfit = spaces[space]
        tree = linkage(Zfit, method="ward")
        train_labels = fcluster(tree, t=k, criterion="maxclust")
        ids = np.unique(train_labels)
        centers = np.vstack([Zfit[train_labels == c].mean(axis=0) for c in ids])

        def assign_ward(A):
            Z = transform_future(A, pca_models)[space]
            d = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            return ids[np.argmin(d, axis=1)]

        assign_future = assign_ward
    elif kind == "spearman":
        scaler = MinMaxScaler().fit(Xfit)
        Xfit_s = scaler.transform(Xfit)
        tree = linkage(spearman_condensed(Xfit_s), method="average")
        train_labels = fcluster(tree, t=1 - threshold, criterion="distance")
        assign_medoid = spearman_medoid_assigner(Xfit_s, train_labels)

        def assign_spearman(A):
            return assign_medoid(scaler.transform(A))

        assign_future = assign_spearman
    else:
        raise ValueError("kind must be ward_raw, ward_pca95, or spearman")

    ids = np.unique(train_labels)
    train_share = np.array([(train_labels == c).mean() for c in ids])
    rows = [
        {
            "cycle": "train",
            "share_drift_tv": 0.0,
            "n_bookings": len(fit_idx),
            "cancel_rate": meta.iloc[fit_idx][COL_CANCEL].mean(),
            "mean_ADR": meta.iloc[fit_idx][COL_ADR].mean(),
        }
    ]
    for i, block in enumerate(np.array_split(future, n_cycles), 1):
        if not len(block):
            continue
        labels = assign_future(X[block])
        share = np.array([(labels == c).mean() for c in ids])
        rows.append(
            {
                "cycle": i,
                "share_drift_tv": 0.5 * np.abs(share - train_share).sum(),
                "n_bookings": len(block),
                "cancel_rate": meta.iloc[block][COL_CANCEL].mean(),
                "mean_ADR": meta.iloc[block][COL_ADR].mean(),
            }
        )
    return pd.DataFrame(rows)


def cluster_profile(meta, labels):
    d = meta.copy().reset_index(drop=True)
    d["cluster"] = labels
    p = d.groupby("cluster").agg(
        n_bookings=("cluster", "size"),
        LeadTime_mean=("LeadTime", "mean"),
        LeadTime_median=("LeadTime", "median"),
        ADR_mean=(COL_ADR, "mean"),
        ADR_median=(COL_ADR, "median"),
        cancellation_rate_posthoc=(COL_CANCEL, "mean"),
    )
    p.insert(1, "percentage", 100 * p.n_bookings / len(d))
    return p


if __name__ == "__main__":
    import argparse

    from hotel_booking.clustering.config import K_CANDIDATES, N_SAMPLE, SEED
    from hotel_booking.clustering.model.agglomerative import run_grid
    from hotel_booking.clustering.preprocessing.data_loader import load_real_data, validate_inputs

    parser = argparse.ArgumentParser(description="Run and print clustering validation checks.")
    parser.add_argument("--sample", type=int, default=N_SAMPLE)
    parser.add_argument("--k", type=int, default=None)
    args = parser.parse_args()

    X, meta = validate_inputs(*load_real_data())
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(X), min(args.sample, len(X)), replace=False))
    Xs = X[idx]
    ms = meta.iloc[idx].reset_index(drop=True)

    spaces, _, _ = fit_pca_spaces(Xs)
    results, trees = run_grid(spaces, Xs)
    raw = results[
        (results.space == "raw")
        & (results.linkage == "ward")
        & (results.requested_k.isin(K_CANDIDATES))
    ]
    k = args.k or int(raw.sort_values("silhouette").iloc[-1].requested_k)
    labels_raw = fcluster(trees[("raw", "ward")], t=k, criterion="maxclust")
    labels_pca = fcluster(trees[("pca95", "ward")], t=k, criterion="maxclust")

    print(f"=== Using Ward k={k} on sample n={len(Xs)} (full n={len(X)}) ===")

    thr, thr_labels, _, _ = paper_threshold_experiment(Xs)
    print("\n--- 1. Spearman Threshold Experiment ---")
    print(thr.round(3).to_string(index=False))

    partitions = {"ward_raw": labels_raw, "ward_pca95": labels_pca}
    partitions.update({f"spearman_{t}": lab for t, lab in thr_labels.items()})
    ari, ami = agreement(partitions)
    print("\n--- 2a. Partition Agreement (ARI) ---")
    print(ari.round(3).to_string())
    print("\n--- 2b. Partition Agreement (AMI) ---")
    print(ami.round(3).to_string())

    prof = cluster_profile(ms, labels_raw)
    prof["medoid_row"] = pd.Series(medoids(Xs, labels_raw))
    print("\n--- 3. Cluster Profiles & Medoids (Ward Raw) ---")
    print(prof.round(2).to_string())

    print("\n--- 4. Temporal Generalisation (Drift Over 5 Future Cycles) ---")
    for kind in ("ward_raw", "ward_pca95", "spearman"):
        print(f"\n[{kind}]")
        temporal_df = temporal_generalisation(
            X, meta, kind=kind, k=k, threshold=0.8, fit_size=min(args.sample, 1000)
        )
        print(temporal_df.round(3).to_string(index=False))
