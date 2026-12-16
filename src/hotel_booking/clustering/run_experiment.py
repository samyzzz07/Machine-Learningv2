"""Run agglomerative clustering or train K-means on Phase 1 bookings.

Examples:
    python run_experiment.py --demo --sample 1000
    python run_experiment.py --algorithm kmeans --k 4
"""

import argparse

import numpy as np
from scipy.cluster.hierarchy import fcluster

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import (
    FIGURE_DIR,
    K_CANDIDATES,
    N_CLUSTERS,
    N_SAMPLE,
    OUTPUT_DIR,
    SEED,
)
from hotel_booking.clustering.model.agglomerative import (
    nearest_centroid_assigner,
    run_grid,
    shortlist,
)
from hotel_booking.clustering.model.validation import (
    agreement,
    cluster_profile,
    medoids,
    paper_threshold_experiment,
    temporal_generalisation,
)
from hotel_booking.clustering.preprocessing.data_loader import (
    load_demo,
    load_real_data_splits,
    validate_inputs,
)
from hotel_booking.clustering.preprocessing.pca_clusters import fit_pca_spaces, transform_future
from hotel_booking.clustering.run_kmeans import run_kmeans
from hotel_booking.clustering.run_representativeness import (
    run_phase1_representativeness,
    run_tight_vs_dispersed_fixture,
)
from hotel_booking.clustering.visualization import (
    plot_clusters_2d,
    plot_dendrogram,
    plot_metrics,
    plot_pca_variance,
    plot_thresholds,
)
from hotel_booking.evaluation.representativeness import (
    build_phase1_independent_views,
    evaluate_representativeness,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--algorithm",
        choices=("agglomerative", "kmeans", "representativeness"),
        default="agglomerative",
    )
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--sample", type=int, default=N_SAMPLE)
    ap.add_argument("--k", type=int, default=None)
    args = ap.parse_args()
    if args.algorithm == "representativeness":
        if args.demo:
            res = run_tight_vs_dispersed_fixture()
        else:
            res = run_phase1_representativeness()
        print("Representativeness report:", res["report_path"].resolve())
        return
    if args.algorithm == "kmeans":
        if args.demo:
            ap.error("K-means training requires the Phase 1 CSV.")
        run_kmeans(N_CLUSTERS if args.k is None else args.k)
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    if args.demo:
        X, meta = validate_inputs(*load_demo())
        idx = np.sort(rng.choice(len(X), min(args.sample, len(X)), replace=False))
        Xs = X[idx]
        ms = meta.iloc[idx].reset_index(drop=True)
        X_val = None
        print("Full shape:", X.shape, " Sample:", Xs.shape)
    else:
        splits = load_real_data_splits()
        X, meta = validate_inputs(splits.X_all, splits.meta_all)
        X_train, meta_train = validate_inputs(splits.X_train, splits.meta_train)
        X_val, _ = validate_inputs(splits.X_val, splits.meta_val)
        idx = np.sort(rng.choice(len(X_train), min(args.sample, len(X_train)), replace=False))
        Xs = X_train[idx]
        ms = meta_train.iloc[idx].reset_index(drop=True)
        print(
            "Train shape (70%):",
            X_train.shape,
            " Val shape (20%):",
            X_val.shape,
            " Train sample:",
            Xs.shape,
        )

    # 1. PCA (fit strictly on training sample)
    spaces, pca_models, cumulative = fit_pca_spaces(Xs)
    val_spaces = None if X_val is None else transform_future(X_val, pca_models)
    for name, Z in spaces.items():
        print(name, Z.shape)
    plot_pca_variance(cumulative, FIGURE_DIR)

    # 2. Agglomerative on raw, PCA90, PCA95 (fit on train sample, evaluate on validation split)
    results, trees = run_grid(spaces, Xs, val_spaces=val_spaces, X_val_common=X_val)
    results.to_csv(OUTPUT_DIR / "agglomerative_baseline_results.csv", index=False)
    best = shortlist(results)
    best.to_csv(OUTPUT_DIR / "agglomerative_candidate_shortlist.csv", index=False)
    print(best.round(3).to_string(index=False))
    plot_metrics(results, FIGURE_DIR)

    raw = results[
        (results.space == "raw")
        & (results.linkage == "ward")
        & (results.requested_k.isin(K_CANDIDATES))
    ]
    k = args.k or int(raw.sort_values("silhouette").iloc[-1].requested_k)
    labels_raw = fcluster(trees[("raw", "ward")], t=k, criterion="maxclust")
    labels_pca = fcluster(trees[("pca95", "ward")], t=k, criterion="maxclust")

    # 3. Paper-inspired Spearman / average-linkage threshold clustering
    thr, thr_labels, sp_tree, scaler = paper_threshold_experiment(Xs)
    thr.to_csv(OUTPUT_DIR / "paper_spearman_threshold_results.csv", index=False)
    plot_thresholds(thr, FIGURE_DIR)

    # 4. Compare partitions using ARI and AMI
    partitions = {"ward_raw": labels_raw, "ward_pca95": labels_pca}
    partitions.update({f"spearman_{t}": lab for t, lab in thr_labels.items()})
    ari, ami = agreement(partitions)
    ari.to_csv(OUTPUT_DIR / "partition_agreement_ari.csv")
    ami.to_csv(OUTPUT_DIR / "partition_agreement_ami.csv")

    # 5. Medoids, cluster profiles, and held-out cluster representativeness
    prof = cluster_profile(ms, labels_raw)
    med = medoids(Xs, labels_raw)
    prof["medoid_row_in_sample"] = __import__("pandas").Series(med)
    prof.to_csv(OUTPUT_DIR / "cluster_profiles_raw_ward.csv")

    if X_val is not None:
        assign_ward = nearest_centroid_assigner(Xs, labels_raw)
        val_labels_raw = assign_ward(X_val)
        ind_views = build_phase1_independent_views(
            splits.df_train.iloc[idx].reset_index(drop=True),
            splits.df_val,
            clustering_features=splits.feature_groups.all_features,
        )
        rep_res = evaluate_representativeness(
            X_train_cluster=Xs,
            X_eval_cluster=X_val,
            train_labels=labels_raw,
            eval_labels=val_labels_raw,
            cluster_metric="euclidean",
            sample_ids_train=idx.tolist(),
            independent_views=ind_views,
            assignment_rule="Agglomerative(ward) + nearest_training_centroid (euclidean)",
            uses_nearest_medoid_assignment=False,
            seed=SEED,
            config_name=f"ward_raw_k{k}",
            model_name="Agglomerative (ward)",
            split_name="validation_20pct",
        )
        rep_res.summary_df.to_csv(
            OUTPUT_DIR / "representativeness_ward_raw_summary.csv", index=False
        )
        rep_res.per_cluster_df.to_csv(
            OUTPUT_DIR / "representativeness_ward_raw_per_cluster.csv", index=False
        )
        rep_res.baseline_df.to_csv(
            OUTPUT_DIR / "representativeness_ward_raw_baselines.csv", index=False
        )
    else:
        # Demo mode: evaluate held-out representativeness on remaining demo rows.
        remaining = np.setdiff1d(np.arange(len(X)), idx)
        if len(remaining) > 0:
            assign_ward = nearest_centroid_assigner(Xs, labels_raw)
            eval_labels_demo = assign_ward(X[remaining])
            demo_ind = build_phase1_independent_views(
                meta.iloc[idx].reset_index(drop=True),
                meta.iloc[remaining].reset_index(drop=True),
                clustering_features=("LeadTime",),
                include_posthoc_outcomes=True,
                include_excluded_attributes=False,
            )
            rep_res = evaluate_representativeness(
                X_train_cluster=Xs,
                X_eval_cluster=X[remaining],
                train_labels=labels_raw,
                eval_labels=eval_labels_demo,
                cluster_metric="euclidean",
                sample_ids_train=idx.tolist(),
                independent_views=demo_ind,
                assignment_rule="Agglomerative(ward) + nearest_training_centroid (euclidean)",
                uses_nearest_medoid_assignment=False,
                seed=SEED,
                config_name=f"demo_ward_raw_k{k}",
                model_name="Agglomerative (ward)",
                split_name="demo_holdout",
            )
            rep_res.summary_df.to_csv(
                OUTPUT_DIR / "representativeness_ward_raw_summary.csv", index=False
            )
            rep_res.per_cluster_df.to_csv(
                OUTPUT_DIR / "representativeness_ward_raw_per_cluster.csv", index=False
            )

    # 6. Temporal generalisation analogue, using BookingDate
    for kind in ("ward_raw", "ward_pca95", "spearman"):
        temporal_generalisation(
            X, meta, kind=kind, k=k, threshold=0.8, fit_size=min(args.sample, 1000)
        ).to_csv(OUTPUT_DIR / f"temporal_{kind}.csv", index=False)

    # 7. Visualizations
    plot_dendrogram(
        trees[("raw", "ward")],
        FIGURE_DIR / "dendrogram_raw_ward.png",
        "Ward dendrogram on raw features",
    )
    plot_clusters_2d(
        Xs,
        labels_raw,
        FIGURE_DIR / "raw_ward_clusters_2d.png",
        "Raw/Ward clusters projected into 2D PCA",
    )
    plot_clusters_2d(
        Xs,
        labels_pca,
        FIGURE_DIR / "pca95_ward_clusters_2d.png",
        "PCA95/Ward clusters projected into 2D PCA",
    )
    print("Finished. Outputs:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
