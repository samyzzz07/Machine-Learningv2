"""Run the Phase 1 K-means training, evaluation, and artifact export."""
from datetime import datetime

import joblib
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score

from hotel_booking.clustering.config import (
    FIGURE_DIR,
    LOG_PATH,
    MODEL_PATH,
    N_CLUSTERS,
    NOTES,
    OUTPUT_PATH,
    PREDICTION_PATH,
    SEED,
)
from hotel_booking.clustering.model.kmeans import build_kmeans
from hotel_booking.clustering.preprocessing.data_loader import load_phase1_data
from hotel_booking.clustering.visualization_kmeans import plot_kmeans_validation


def run_kmeans(n_clusters=N_CLUSTERS):
    df, (df_train, df_val, df_predict), feature_groups = load_phase1_data()
    all_features = feature_groups.all_features
    numeric_features = feature_groups.numeric_features

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    X_train = df_train[all_features].copy()
    X_val = df_val[all_features].copy()

    print("\nDataset split completed!")
    print("Training data  (70%):", X_train.shape)
    print("Validation data (20%):", X_val.shape)
    print("Prediction data (10%):", df_predict.shape)

    df_predict.to_csv(PREDICTION_PATH, index=False)
    print("Prediction set saved at:", PREDICTION_PATH)

    model = build_kmeans(n_clusters, feature_groups)

    print("\nTraining K-Means model...")

    model.fit(X_train)

    print("Training completed!")


    train_labels = model.predict(X_train)
    val_labels = model.predict(X_val)


    kmeans = model.named_steps["kmeans"]
    fitted_preprocessor = model.named_steps["preprocessor"]

    print("\nModel Evaluation")
    print("Training Inertia:", kmeans.inertia_)

    X_train_processed = fitted_preprocessor.transform(X_train)
    X_val_processed = fitted_preprocessor.transform(X_val)

    val_inertia = -kmeans.score(X_val_processed)
    print("Validation Inertia:", val_inertia)

    train_silhouette = None
    val_silhouette = None

    if 2 <= len(set(train_labels)) < len(train_labels):
        train_silhouette = silhouette_score(
            X_train_processed,
            train_labels,
            sample_size=min(3000, len(train_labels)),
            random_state=SEED
        )
        print("Training Silhouette Score:", train_silhouette)

    if 2 <= len(set(val_labels)) < len(val_labels):
        val_silhouette = silhouette_score(
            X_val_processed,
            val_labels,
            sample_size=min(3000, len(val_labels)),
            random_state=SEED
        )
        print("Validation Silhouette Score:", val_silhouette)
    else:
        print("Validation Silhouette Score cannot be calculated.")

    X_val_dense = (
        X_val_processed.toarray()
        if hasattr(X_val_processed, "toarray")
        else X_val_processed
    )
    val_db = None
    if 2 <= len(set(val_labels)) < len(val_labels):
        val_db = davies_bouldin_score(X_val_dense, val_labels)
        print("Validation Davies-Bouldin Score:", val_db)

    df["Cluster"] = model.predict(df[all_features])

    print("\nNumber of bookings in each cluster:")
    print(df["Cluster"].value_counts().sort_index())

    print("\nCluster Profiles:")
    print(df.groupby("Cluster")[numeric_features].mean().round(2))

    profile_only = [
        c for c in ["ADR", "HasPreviousCancellation", "HasPreviousBookings"]
        if c in df.columns
    ]
    print("\nProfile-only columns per cluster:")
    print(df.groupby("Cluster")[profile_only].mean().round(2))

    print("\nCluster share (%):")
    print((df["Cluster"].value_counts(normalize=True).sort_index() * 100).round(2))

    for col in ["Meal", "MarketSegment", "CustomerType", "DepositType", "ReservedRoomType"]:
        if col in df.columns:
            print(f"\n{col} by cluster (row %):")
            print((pd.crosstab(df["Cluster"], df[col], normalize="index") * 100).round(1))

    joblib.dump(model, MODEL_PATH)
    print("\nTrained model saved at:", MODEL_PATH)

    df.to_csv(OUTPUT_PATH, index=False)
    print("Clustered dataset saved at:", OUTPUT_PATH)

    cluster_sizes = df["Cluster"].value_counts().sort_index().to_dict()

    log_row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "k": n_clusters,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "predict_size": len(df_predict),
        "train_inertia": round(kmeans.inertia_, 2),
        "val_inertia": round(val_inertia, 2),
        "train_inertia_per_sample": round(kmeans.inertia_ / len(X_train), 4),
        "val_inertia_per_sample": round(val_inertia / len(X_val), 4),
        "train_silhouette": None if train_silhouette is None else round(train_silhouette, 4),
        "val_silhouette": None if val_silhouette is None else round(val_silhouette, 4),
        "val_davies_bouldin": None if val_db is None else round(val_db, 4),
        "cluster_sizes": str(cluster_sizes),
        "notes": NOTES,
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([log_row]).to_csv(
        LOG_PATH,
        mode="a",
        header=not LOG_PATH.exists(),
        index=False
    )

    print("Attempt logged at:", LOG_PATH)

    figure_path = FIGURE_DIR / f"kmeans_validation_k{n_clusters}.png"
    plot_kmeans_validation(X_val_dense, val_labels, kmeans.cluster_centers_, figure_path)
    print("Validation figure saved at:", figure_path)

    print("\nK-Means training process completed successfully!")
