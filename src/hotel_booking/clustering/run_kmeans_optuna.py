"""Standalone runner for Optuna hyperparameter tuning of K-Means clustering.

Saves all artifacts, tables, and plots inside outputs/kmeans_optuna/ without
modifying any original K-Means scripts, logs, or saved models.

Usage:
    python src/hotel_booking/clustering/run_kmeans_optuna.py
    python src/hotel_booking/clustering/run_kmeans_optuna.py --trials 50 --cv 3
"""

import argparse
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, SEED, USE_ADR
from hotel_booking.clustering.model.kmeans_optuna import (
    BASELINE_KMEANS_PARAMS,
    OPTUNA_OUTPUT_DIR,
    build_cluster_profiles,
    build_tuned_kmeans,
    evaluate_kmeans_pipeline,
    predict_tuned_kmeans,
    save_tuned_kmeans_artifact,
    tune_kmeans_with_optuna,
)
from hotel_booking.clustering.preprocessing.data_loader import load_phase1_data
from hotel_booking.clustering.score_logger import log_model_score


def _plot_optuna_history(trials_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Optuna optimization history and CV Silhouette across n_clusters."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: optimization history (trial objective + running best)
    ax = axes[0]
    vals = trials_df["objective_value"].to_numpy(dtype=float)
    best_so_far = np.maximum.accumulate(vals)
    ax.plot(trials_df["trial_number"], vals, "o", alpha=0.65, label="Trial CV objective")
    ax.plot(trials_df["trial_number"], best_so_far, "-", lw=2.2, color="crimson", label="Best so far")
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Unsupervised CV Objective (Silhouette)")
    ax.set_title("Optuna K-Means Optimization History")
    ax.legend()
    ax.grid(alpha=0.25)

    # Right: CV Silhouette by n_clusters (balanced trials)
    ax = axes[1]
    bal = trials_df[trials_df["balanced"] == True]  # noqa: E712
    if bal.empty:
        bal = trials_df
    by_k = bal.groupby("n_clusters")["cv_silhouette_mean"].agg(["max", "mean"]).reset_index()
    ax.plot(by_k["n_clusters"], by_k["max"], "o-", lw=2, label="Best CV Silhouette")
    ax.plot(by_k["n_clusters"], by_k["mean"], "s--", alpha=0.7, label="Mean CV Silhouette")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("CV Silhouette Score")
    ax.set_title("CV Silhouette by k (Balanced Trials)")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_validation_pca(
    X_val_proc: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    k: int,
    out_path: Path,
) -> None:
    """Project standardized validation points and centroids into 2D PCA for visualization."""
    pca = PCA(n_components=2, random_state=SEED)
    X_2d = pca.fit_transform(X_val_proc)
    C_2d = pca.transform(centers)
    ev = pca.explained_variance_ratio_ * 100.0

    plt.figure(figsize=(8.5, 6))
    sc = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="tab10", s=10, alpha=0.55)
    plt.scatter(
        C_2d[:, 0],
        C_2d[:, 1],
        c="black",
        marker="X",
        s=150,
        edgecolor="white",
        linewidth=1.2,
        label="Centroids",
    )
    plt.xlabel(f"PC1 ({ev[0]:.1f}% var)")
    plt.ylabel(f"PC2 ({ev[1]:.1f}% var)")
    plt.title(f"Optuna-Tuned K-Means Validation Clusters (k={k})")
    plt.colorbar(sc, label="Cluster")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()


def _plot_cluster_sizes(labels: np.ndarray, out_path: Path) -> None:
    """Bar chart of validation cluster counts and shares."""
    uniq, counts = np.unique(labels, return_counts=True)
    shares = 100.0 * counts / counts.sum()

    plt.figure(figsize=(7.5, 4.5))
    bars = plt.bar([str(u) for u in uniq], counts, color="steelblue", edgecolor="black", alpha=0.85)
    for bar, pct in zip(bars, shares):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.xlabel("Cluster")
    plt.ylabel("Number of Validation Bookings")
    plt.title("Optuna-Tuned K-Means Cluster Size Distribution (Validation)")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()


def run_kmeans_optuna(
    *,
    data_path: Path = DATA_PATH,
    n_trials: int = 40,
    cv_splits: int = 3,
    k_min: int = 2,
    k_max: int = 10,
    min_cluster_share: float = 0.05,
    output_dir: Path = OPTUNA_OUTPUT_DIR,
    seed: int = SEED,
) -> dict[str, object]:
    """Run baseline vs. Optuna-tuned K-Means experiment and persist all separate outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, (df_train, df_val, df_predict), feature_groups = load_phase1_data(data_path)
    features = feature_groups.all_features

    print("Loaded dataset:", df.shape)
    print("Features (Trial A):", features)
    print(
        f"Splits -> train: {len(df_train)}, val: {len(df_val)}, "
        f"holdout predict: {len(df_predict)}"
    )

    # 1. Baseline K-Means (default parameters)
    t0 = time.perf_counter()
    baseline_pipe = build_tuned_kmeans(
        feature_groups, **BASELINE_KMEANS_PARAMS, random_state=seed
    )
    baseline_pipe.fit(df_train[features])
    baseline_fit_sec = time.perf_counter() - t0
    baseline_eval = evaluate_kmeans_pipeline(baseline_pipe, df_val[features], seed=seed)

    # 2. Optuna Unsupervised Hyperparameter Optimization on Training Split
    print(
        f"\nRunning Optuna K-Means tuning ({n_trials} trials, {cv_splits}-fold CV, "
        f"k={k_min}..{k_max}, min_cluster_share={min_cluster_share:.0%})..."
    )
    study, best_params, trials_df, tuning_sec = tune_kmeans_with_optuna(
        df_train,
        feature_groups,
        n_trials=n_trials,
        cv_splits=cv_splits,
        k_min=k_min,
        k_max=k_max,
        min_cluster_share=min_cluster_share,
        seed=seed,
    )

    # 3. Refit Best Tuned K-Means Pipeline on Full Training Split & Evaluate on Validation
    t0 = time.perf_counter()
    tuned_pipe = build_tuned_kmeans(feature_groups, **best_params, random_state=seed)
    tuned_pipe.fit(df_train[features])
    tuned_fit_sec = time.perf_counter() - t0
    tuned_eval = evaluate_kmeans_pipeline(tuned_pipe, df_val[features], seed=seed)

    # 4. Save Separate Model Artifact & Verify Retraining-Free Inference
    model_path = save_tuned_kmeans_artifact(
        tuned_pipe,
        feature_names=features,
        best_params=best_params,
        use_adr=USE_ADR,
        model_path=output_dir / "kmeans_optuna_model.pkl",
    )
    reloaded_preds = predict_tuned_kmeans(df_val, model_path=model_path)
    assert np.array_equal(reloaded_preds.to_numpy(), tuned_eval["labels"]), (
        "Reloaded tuned K-Means artifact predictions did not match in-memory pipeline."
    )

    # 5. Comparison Table & Profiles
    best_trial = study.best_trial
    comparison_df = pd.DataFrame(
        [
            {
                "variant": "Baseline K-Means",
                "n_clusters": BASELINE_KMEANS_PARAMS["n_clusters"],
                "init": BASELINE_KMEANS_PARAMS["init"],
                "n_init": BASELINE_KMEANS_PARAMS["n_init"],
                "max_iter": BASELINE_KMEANS_PARAMS["max_iter"],
                "tol": BASELINE_KMEANS_PARAMS["tol"],
                "algorithm": BASELINE_KMEANS_PARAMS["algorithm"],
                "cv_silhouette_mean": np.nan,
                "val_silhouette": round(baseline_eval["val_silhouette"], 4),
                "val_davies_bouldin": round(baseline_eval["val_davies_bouldin"], 4),
                "val_calinski_harabasz": round(baseline_eval["val_calinski_harabasz"], 2),
                "val_inertia_per_sample": round(baseline_eval["val_inertia_per_sample"], 4),
                "min_cluster_pct": round(baseline_eval["min_cluster_pct"], 2),
                "fit_time_sec": round(baseline_fit_sec, 4),
                "tuning_time_sec": 0.0,
            },
            {
                "variant": "Optuna-Tuned K-Means",
                "n_clusters": best_params["n_clusters"],
                "init": best_params["init"],
                "n_init": best_params["n_init"],
                "max_iter": best_params["max_iter"],
                "tol": round(float(best_params["tol"]), 8),
                "algorithm": best_params["algorithm"],
                "cv_silhouette_mean": round(
                    float(best_trial.user_attrs["cv_silhouette_mean"]), 4
                ),
                "val_silhouette": round(tuned_eval["val_silhouette"], 4),
                "val_davies_bouldin": round(tuned_eval["val_davies_bouldin"], 4),
                "val_calinski_harabasz": round(tuned_eval["val_calinski_harabasz"], 2),
                "val_inertia_per_sample": round(tuned_eval["val_inertia_per_sample"], 4),
                "min_cluster_pct": round(tuned_eval["min_cluster_pct"], 2),
                "fit_time_sec": round(tuned_fit_sec, 4),
                "tuning_time_sec": round(tuning_sec, 2),
            },
        ]
    )

    profiles_df = build_cluster_profiles(df_val, tuned_eval["labels"])

    trials_csv = output_dir / "optuna_trials.csv"
    comparison_csv = output_dir / "baseline_vs_tuned_kmeans.csv"
    profiles_csv = output_dir / "kmeans_optuna_cluster_profiles.csv"

    trials_df.to_csv(trials_csv, index=False)
    comparison_df.to_csv(comparison_csv, index=False)
    profiles_df.to_csv(profiles_csv, index=False)

    for row in comparison_df.to_dict(orient="records"):
        log_model_score(
            model="K-Means",
            variant=row["variant"],
            n_clusters=row["n_clusters"],
            cv_silhouette=row["cv_silhouette_mean"],
            val_silhouette=row["val_silhouette"],
            val_davies_bouldin=row["val_davies_bouldin"],
            val_calinski_harabasz=row["val_calinski_harabasz"],
            min_cluster_pct=row["min_cluster_pct"],
            fit_time_sec=row["fit_time_sec"],
            tuning_time_sec=row["tuning_time_sec"],
            extra_metrics={"val_inertia_per_sample": row["val_inertia_per_sample"]},
            hyperparameters={
                "init": row["init"],
                "n_init": row["n_init"],
                "max_iter": row["max_iter"],
                "tol": row["tol"],
                "algorithm": row["algorithm"],
            },
            source_script="run_kmeans_optuna.py",
        )

    # 6. Plots
    _plot_optuna_history(trials_df, output_dir / "optuna_optimization_history.png")
    _plot_validation_pca(
        tuned_eval["X_processed"],
        tuned_eval["labels"],
        tuned_pipe.named_steps["kmeans"].cluster_centers_,
        best_params["n_clusters"],
        output_dir / "kmeans_optuna_validation_pca.png",
    )
    _plot_cluster_sizes(tuned_eval["labels"], output_dir / "kmeans_optuna_cluster_sizes.png")

    print("\n=== Best Optuna Parameters ===")
    for k_name, v_val in best_params.items():
        print(f"  {k_name}: {v_val}")
    print(f"  Best CV Silhouette: {best_trial.user_attrs['cv_silhouette_mean']:.4f} "
          f"(± {best_trial.user_attrs['cv_silhouette_std']:.4f})")
    print(f"  Total Tuning Time:  {tuning_sec:.2f}s")

    print("\n=== Baseline vs. Optuna-Tuned K-Means (Validation Set) ===")
    print(comparison_df.to_string(index=False))

    print("\n=== Tuned K-Means Cluster Profiles (Validation Set; ADR & CancelRate post-hoc) ===")
    print(profiles_df.to_string(index=False))

    print("\nSaved separate outputs to:", output_dir.resolve())
    print("Verified saved model reload & inference:", model_path.resolve())

    return {
        "best_params": best_params,
        "comparison": comparison_df,
        "profiles": profiles_df,
        "trials": trials_df,
        "model_path": model_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna unsupervised tuning for K-Means.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--min-share", type=float, default=0.05)
    parser.add_argument("--output-dir", type=Path, default=OPTUNA_OUTPUT_DIR)
    args = parser.parse_args()

    run_kmeans_optuna(
        data_path=args.data,
        n_trials=args.trials,
        cv_splits=args.cv,
        k_min=args.k_min,
        k_max=args.k_max,
        min_cluster_share=args.min_share,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
