"""Standalone CLI runner for Optuna hyperparameter tuning of GMM."""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.model_selection import train_test_split

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, SEED, USE_ADR
from hotel_booking.clustering.model.gmm_tuned import (
    DEFAULT_K_MAX,
    DEFAULT_K_MIN,
    TUNED_OUTPUT_DIR,
    tune_gmm_optuna,
)
from hotel_booking.clustering.preprocessing.data_loader import (
    build_preprocessor,
    load_demo,
    load_phase1_data,
    validate_inputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune GMM hyperparameters using Optuna with unsupervised criteria."
    )
    parser.add_argument("--demo", action="store_true", help="Run tuning on synthetic demo data.")
    parser.add_argument("--sample", type=int, default=600, help="Sample size for --demo mode.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to Phase 1 CSV.")
    parser.add_argument("--trials", type=int, default=40, help="Number of Optuna trials.")
    parser.add_argument("--k-min", type=int, default=DEFAULT_K_MIN, help="Minimum k to search.")
    parser.add_argument("--k-max", type=int, default=DEFAULT_K_MAX, help="Maximum k to search.")
    parser.add_argument(
        "--min-cluster-pct",
        type=float,
        default=0.02,
        help="Minimum cluster share (0-1) required for a valid trial.",
    )
    parser.add_argument(
        "--no-pca",
        action="store_true",
        help="Disable PCA feature space search and tune on raw preprocessed features only.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TUNED_OUTPUT_DIR,
        help="Output directory for tuned GMM artifacts.",
    )
    args = parser.parse_args()

    if args.demo:
        print("Loading synthetic demo data via data_loader...")
        X, meta = load_demo(n=args.sample)
        X, _ = validate_inputs(X, meta)
        X_rest, X_predict = train_test_split(X, test_size=0.10, random_state=SEED)
        X_train, X_val = train_test_split(X_rest, test_size=0.20 / 0.90, random_state=SEED)
        result = tune_gmm_optuna(
            X_train,
            X_val,
            X_predict=X_predict,
            X_full=X,
            n_trials=args.trials,
            k_min=args.k_min,
            k_max=args.k_max,
            min_cluster_pct=args.min_cluster_pct,
            use_pca_search=not args.no_pca,
            output_dir=args.output_dir,
        )
    else:
        print("Loading and preprocessing Phase 1 data via data_loader...")
        df, (df_train, df_val, df_predict), feature_groups = load_phase1_data(args.data)
        all_features = feature_groups.all_features

        preprocessor = build_preprocessor(feature_groups)
        X_train = preprocessor.fit_transform(df_train[all_features])
        X_val = preprocessor.transform(df_val[all_features])
        X_predict = preprocessor.transform(df_predict[all_features])
        X_all = preprocessor.transform(df[all_features])
        adr_cap = float(df_train["ADR"].quantile(0.99)) if USE_ADR else None

        print(
            f"Preprocessed shapes -> train: {X_train.shape}, "
            f"val: {X_val.shape}, holdout: {X_predict.shape}"
        )

        result = tune_gmm_optuna(
            X_train,
            X_val,
            X_predict=X_predict,
            X_full=X_all,
            feature_names=all_features,
            preprocessor=preprocessor,
            use_adr=USE_ADR,
            adr_cap=adr_cap,
            n_trials=args.trials,
            k_min=args.k_min,
            k_max=args.k_max,
            min_cluster_pct=args.min_cluster_pct,
            use_pca_search=not args.no_pca,
            output_dir=args.output_dir,
        )

    summary = result["summary"]
    comparison = result["comparison_df"]

    print("\n=== Optuna GMM Tuning Complete ===")
    print(f"Trials: {summary['n_trials']} | Total time: {summary['total_tuning_time_sec']}s")
    print("Best parameters:", summary["best_params"])
    print("\nBaseline vs. Tuned GMM:")
    cols = [
        "model",
        "split",
        "feature_space",
        "n_components",
        "covariance_type",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "avg_log_likelihood",
        "min_cluster_pct",
    ]
    print(comparison[cols].round(4).to_string(index=False))
    print(f"\nTuned artifacts saved in: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
