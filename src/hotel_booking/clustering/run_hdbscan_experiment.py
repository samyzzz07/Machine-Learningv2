
import argparse
import joblib
import pandas as pd

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import (
    DATA_PATH,
    COL_CANCEL,
    COL_ADR
)

from hotel_booking.clustering.preprocessing.data_loader import (
    load_real_data,
    validate_inputs
)

from hotel_booking.clustering.model.hdbscan_model import (
    run_hdbscan_experiments
)

from hotel_booking.clustering.visualization_hdbscan import (
    plot_metrics,
    plot_cluster_sizes,
    plot_clusters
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

    # Reuse the existing Phase 1 preprocessing
    X, meta = load_real_data(args.data)

    X, meta = validate_inputs(X, meta)

    # Load original booking rows
    df = pd.read_csv(args.data).reset_index(drop=True)

    if len(df) != len(X):
        raise ValueError(
            "Original data and prepared features have different row counts."
        )

    print("Full feature matrix:", X.shape)

    # Sample the same rows from features, metadata and original data
    if args.sample > 0 and len(X) > args.sample:

        sampled_indices = meta.sample(
            n=args.sample,
            random_state=42
        ).index

        X = X[sampled_indices]
        meta = meta.iloc[sampled_indices].reset_index(drop=True)
        df = df.iloc[sampled_indices].reset_index(drop=True)

    print("Experiment feature matrix:", X.shape)

    print("\nRunning HDBSCAN experiments...")

    results, models = run_hdbscan_experiments(X)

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
    best_labels = models[best_key]["labels"]

    # Save the model
    joblib.dump(
        {
            "model": best_model,
            "min_cluster_size": best_key[0],
            "min_samples": best_key[1]
        },
        OUTPUT_DIR / "best_hdbscan_model.pkl"
    )

    # Save bookings with their cluster labels
    df["HDBSCAN_Cluster"] = best_labels

    df.to_csv(
        OUTPUT_DIR / "hdbscan_clustered.csv",
        index=False
    )

    # Create cluster profiles using metadata
    profile_data = meta.copy()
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
    print("Noise percentage:", round(best["noise_percentage"], 2), "%")
    print("Silhouette:", round(best["silhouette"], 4))

    print("\nCreating visualizations...")

    plot_metrics(results, OUTPUT_DIR)
    plot_cluster_sizes(best_labels, OUTPUT_DIR)
    plot_clusters(X, best_labels, OUTPUT_DIR)

    print("\nHDBSCAN experiment completed!")
    print("Outputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
