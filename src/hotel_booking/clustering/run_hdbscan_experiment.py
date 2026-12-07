
import argparse
import sys
from pathlib import Path

import joblib

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import COL_ADR, COL_CANCEL, DATA_PATH
from hotel_booking.clustering.model.hdbscan_model import run_hdbscan_experiments
from hotel_booking.clustering.preprocessing.data_loader import (
    load_real_data_splits,
    validate_inputs,
)
from hotel_booking.clustering.visualization_hdbscan import (
    plot_cluster_sizes,
    plot_clusters,
    plot_metrics,
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "outputs"
    / "hdbscan"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample",
        type=int,
        default=1500
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(DATA_PATH)
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Phase 1 data...")

    # Reuse the shared Phase 1 preprocessing fitted strictly on the 70% training split
    splits = load_real_data_splits(args.data)

    X_train, meta_train = validate_inputs(splits.X_train, splits.meta_train)
    X_val, meta_val = validate_inputs(splits.X_val, splits.meta_val)
    df_val = splits.df_val.reset_index(drop=True)

    print("Training feature matrix (70%):", X_train.shape)
    print("Validation feature matrix (20%):", X_val.shape)

    # Sample strictly from the 70% training split (never from validation or holdout)
    if args.sample > 0 and len(X_train) > args.sample:

        sampled_indices = meta_train.sample(
            n=args.sample,
            random_state=42
        ).index

        X_train_fit = X_train[sampled_indices]
    else:
        X_train_fit = X_train

    print("Experiment training matrix:", X_train_fit.shape)

    print("\nRunning HDBSCAN experiments...")

    results, models = run_hdbscan_experiments(X_train_fit, X_val=X_val)

    # Save all experiment results
    results.to_csv(
        OUTPUT_DIR / "hdbscan_results.csv",
        index=False
    )

    print("\nExperiment results:")
    print(results.to_string(index=False))

    # Select the best macro-level model using Silhouette with guardrails against over-fragmentation
    valid_results = results[
        (results["n_clusters"] >= 2)
        & (results["n_clusters"] <= 10)
        & (results["noise_percentage"] <= 25.0)
    ].dropna(subset=["silhouette"])

    if valid_results.empty:
        valid_results = results[
            results["n_clusters"] >= 2
        ].dropna(subset=["silhouette"])

    if valid_results.empty:
        print("No valid clustering solution was found.")
        return

    best = valid_results.sort_values(
        "silhouette",
        ascending=False
    ).iloc[0]

    best_key = (
        int(best["min_cluster_size"]),
        int(best["min_samples"])
    )

    best_model = models[best_key]["model"]
    best_labels = models[best_key]["val_labels"]

    # Save the model
    joblib.dump(
        {
            "model": best_model,
            "preprocessor": splits.preprocessor,
            "min_cluster_size": best_key[0],
            "min_samples": best_key[1]
        },
        OUTPUT_DIR / "best_hdbscan_model.pkl"
    )

    # Save validation bookings with their cluster labels
    df_val["HDBSCAN_Cluster"] = best_labels

    df_val.to_csv(
        OUTPUT_DIR / "hdbscan_clustered.csv",
        index=False
    )

    # Create cluster profiles using validation metadata
    profile_data = meta_val.copy()
    profile_data["HDBSCAN_Cluster"] = best_labels

    profile = profile_data.groupby(
        "HDBSCAN_Cluster"
    ).agg(
        booking_count=("LeadTime", "size"),
        mean_lead_time=("LeadTime", "mean"),
        mean_ADR=(COL_ADR, "mean"),
        cancellation_rate=(COL_CANCEL, "mean")
    ).reset_index()

    profile.to_csv(
        OUTPUT_DIR / "hdbscan_cluster_profiles.csv",
        index=False
    )

    print("\nSelected model:")
    print("min_cluster_size:", best_key[0])
    print("min_samples:", best_key[1])
    print("Number of clusters:", best["n_clusters"])
    print("Noise percentage (train sample):", round(best["noise_percentage"], 2), "%")
    print("Sample Silhouette (train):", round(best["sample_silhouette"], 4))
    print("Validation Silhouette (20%):", round(best["silhouette"], 4))

    print("\nCreating visualizations...")

    plot_metrics(results, OUTPUT_DIR)
    plot_cluster_sizes(best_labels, OUTPUT_DIR)
    plot_clusters(X_val, best_labels, OUTPUT_DIR)

    print("\nHDBSCAN experiment completed!")
    print("Outputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
