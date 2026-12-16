"""Run GMM clustering experiments using preprocessing from data_loader."""

import argparse
from pathlib import Path

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, USE_ADR
from hotel_booking.clustering.model.train_gmm import train_gmm
from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    build_preprocessor,
    load_demo,
    load_phase1_data,
    validate_inputs,
)
from hotel_booking.clustering.visualization_gmm import (
    plot_cluster_sizes,
    plot_clusters,
    plot_model_metrics,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    if args.demo:
        print("Loading demo data via data_loader...")
        X, meta = load_demo(n=args.sample)
        X, _ = validate_inputs(X, meta)
        print("Dataset shape:", X.shape)

        model_data, results, clustered = train_gmm(X)
        X_plot = X
    else:
        print("Loading and preprocessing Phase 1 data via data_loader...")
        df, (df_train, df_val, _), feature_groups = load_phase1_data(args.data)
        all_features = feature_groups.all_features

        preprocessor = build_preprocessor(feature_groups)
        X_train = as_dense_float(preprocessor.fit_transform(df_train[all_features]))
        X_val = as_dense_float(preprocessor.transform(df_val[all_features]))
        X_all = as_dense_float(preprocessor.transform(df[all_features]))
        adr_cap = float(df_train["ADR"].quantile(0.99)) if USE_ADR else None

        print("Full preprocessed shape:", X_all.shape)
        print("Training shape (70%):", X_train.shape)
        print("Validation shape (20%):", X_val.shape)

        model_data, results, clustered = train_gmm(
            X_train,
            feature_names=all_features,
            preprocessor=preprocessor,
            X_val=X_val,
            X_full=X_all,
            use_adr=USE_ADR,
            adr_cap=adr_cap,
        )
        X_plot = X_all

    # Create visualizations
    model = model_data["model"]
    plot_model_metrics(results)
    plot_clusters(X_plot, model)
    plot_cluster_sizes(clustered["Cluster"])

    print("\nGMM experiment completed!")
    print("Results saved in clustering/outputs/gmm/")


if __name__ == "__main__":
    main()
