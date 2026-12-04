
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from hotel_booking.clustering.model.train_gmm import train_gmm
from hotel_booking.clustering.visualization_gmm import (
    plot_model_metrics,
    plot_clusters,
    plot_cluster_sizes
)


def load_demo_data(sample_size):

    X, _ = make_blobs(
        n_samples=sample_size,
        n_features=6,
        centers=5,
        random_state=42
    )

    return pd.DataFrame(
        X,
        columns=[f"Feature_{i}" for i in range(6)]
    )


def load_real_data(path):

    data = pd.read_csv(path)

    # Keep numeric columns only
    X = data.select_dtypes(include=np.number)

    if X.empty:
        raise ValueError("No numeric features found in the CSV.")

    # Remove rows with missing or infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna()

    if len(X) < 3:
        raise ValueError("Not enough valid rows for GMM.")

    return X


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--demo",
        action="store_true"
    )

    parser.add_argument(
        "--sample",
        type=int,
        default=300
    )

    parser.add_argument(
        "--data",
        type=str,
        default=None
    )

    args = parser.parse_args()

    if args.demo:
        print("Loading demo data...")
        X = load_demo_data(args.sample)

    elif args.data:
        print("Loading real preprocessed data...")
        X = load_real_data(args.data)

    else:
        parser.error("Use --demo or provide --data PATH")

    print("Dataset shape:", X.shape)

    # Train and evaluate GMM
    model_data, results, clustered = train_gmm(
        X,
        feature_names=list(X.columns)
    )

    # Create visualizations
    scaler = model_data["scaler"]
    model = model_data["model"]

    X_scaled = scaler.transform(X)

    plot_model_metrics(results)
    plot_clusters(X_scaled, model)
    plot_cluster_sizes(clustered["Cluster"])

    print("\nGMM experiment completed!")
    print("Results saved in clustering/outputs/gmm/")


if __name__ == "__main__":
    main()
