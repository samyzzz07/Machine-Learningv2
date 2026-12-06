"""Run manual E-means baselines on the shared Phase 1 train/validation split."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, SEED
from hotel_booking.clustering.model.emeans_model import EMeans, FeatureMatrix
from hotel_booking.clustering.preprocessing import data_loader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_CLUSTERS = [2, 3, 4, 5, 6, 7, 8, 9, 10]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "emeans"
METRICS = {
    "silhouette": ("silhouette_score", "Validation Silhouette Score"),
    "calinski_harabasz": ("calinski_harabasz_score", "Validation Calinski–Harabasz Index"),
    "davies_bouldin": ("davies_bouldin_score", "Validation Davies–Bouldin Index"),
    "inertia": ("inertia", "Training inertia (elbow plot)"),
    "mean_squared_loss": ("mean_squared_loss", "Validation mean squared assignment loss"),
    "training_time": ("training_time", "Training time (seconds)"),
}
SELECTION_CRITERIA = ("silhouette", "calinski_harabasz", "davies_bouldin")


def _sample_indices(n: int, limit: int, seed: int) -> np.ndarray:
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=limit, replace=False))


def _valid_metric_labels(labels: np.ndarray) -> bool:
    return 2 <= np.unique(labels).size < len(labels)


def _supplementary_data(X: FeatureMatrix, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not sparse.issparse(X):
        return X, np.arange(X.shape[0])
    # sklearn's CH and DB need dense input. Cap the dense copy at about 32 MiB
    # and use identical validation rows for these metrics across configurations.
    max_rows = max(1, 4_194_304 // X.shape[1])
    rows = _sample_indices(X.shape[0], max_rows, seed)
    return data_loader.as_dense_float(X[rows]), rows


def _save_plot(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=160)
    plt.close(fig)


def _plot_metrics(results: pd.DataFrame, best: pd.Series, output_dir: Path) -> None:
    display = results.sort_values("n_clusters")
    for name, (column, title) in METRICS.items():
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(display["n_clusters"], display[column], "o-" if len(display) > 1 else "o")
        if pd.notna(best[column]):
            ax.scatter(
                best["n_clusters"],
                best[column],
                s=110,
                facecolors="none",
                edgecolors="tab:orange",
                linewidths=2,
                label="Selected",
                zorder=3,
            )
            ax.legend()
        if display[column].isna().all():
            ax.text(
                0.5,
                0.5,
                "Undefined for the observed assignments",
                transform=ax.transAxes,
                ha="center",
            )
        ax.set(title=f"E-means · {title}", xlabel="Requested clusters", ylabel=title)
        ax.set_xticks(display["n_clusters"])
        _save_plot(fig, output_dir, name)


def _plot_selected(
    model: EMeans,
    X_train: FeatureMatrix,
    X_val: FeatureMatrix,
    labels: np.ndarray,
    seed: int,
    output_dir: Path,
) -> None:
    counts = np.bincount(labels, minlength=model.n_clusters)
    cluster_ids = np.arange(len(counts))
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(cluster_ids, counts)
    ax.bar_label(bars, labels=[f"{count / len(labels):.1%}" for count in counts], padding=3)
    ax.margins(y=0.15)
    ax.set(
        title="E-means validation cluster sizes",
        xlabel="Cluster",
        ylabel="Number of bookings",
        xticks=cluster_ids,
    )
    _save_plot(fig, output_dir, "cluster_sizes")

    sample_train = X_train[_sample_indices(X_train.shape[0], 5000, seed)]
    plot_rows = _sample_indices(len(labels), 5000, seed)
    sample_val = X_val[plot_rows]
    n_components = min(2, *sample_train.shape)
    # TruncatedSVD avoids centering a sparse matrix. A single feature fits
    # comfortably in memory and can be projected with ordinary 1D PCA.
    if sparse.issparse(sample_train) and sample_train.shape[1] > 1:
        projection = TruncatedSVD(n_components=n_components, random_state=seed)
        method = "Truncated SVD"
    else:
        sample_train = data_loader.as_dense_float(sample_train)
        sample_val = data_loader.as_dense_float(sample_val)
        projection = PCA(n_components=n_components, svd_solver="full")
        method = "PCA"
    with np.errstate(invalid="ignore", divide="ignore"):
        projection.fit(sample_train)
    points = projection.transform(sample_val)
    centers = projection.transform(model.cluster_centers_)
    variance = projection.explained_variance_ratio_
    if points.shape[1] == 1:
        points = np.pad(points, ((0, 0), (0, 1)))
        centers = np.pad(centers, ((0, 0), (0, 1)))
        variance = np.append(variance, np.nan)
    axis_labels = [
        f"Component {i} ({ratio:.1%} explained variance)"
        if np.isfinite(ratio)
        else f"Component {i} (variance unavailable)"
        for i, ratio in enumerate(variance, start=1)
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        *points.T,
        c=labels[plot_rows],
        cmap="tab10",
        vmin=-0.5,
        vmax=len(counts) - 0.5,
        s=15,
        alpha=0.65,
    )
    ax.scatter(*centers.T, c="black", s=80, marker="X", label="Centroids")
    ax.set(
        title=f"E-means validation clusters ({method})",
        xlabel=axis_labels[0],
        ylabel=axis_labels[1],
    )
    fig.colorbar(scatter, ax=ax, label="Cluster", ticks=cluster_ids)
    ax.legend()
    _save_plot(fig, output_dir, "clusters_pca")

    epochs = np.arange(1, model.n_iter_ + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, model.loss_history_, "o-", label="EMA centroids")
    ax.scatter(
        epochs[-1] + 1,
        model.finalization_loss_,
        color="tab:orange",
        marker="D",
        label="Last-epoch mean",
    )
    ax.set(
        title=f"E-means convergence (k={model.n_clusters})",
        xlabel="Checkpoint",
        ylabel="Mean squared assignment loss (fixed training sample)",
    )
    ax.set_xticks([*epochs, epochs[-1] + 1], [*map(str, epochs), "Finalized"])
    ax.legend()
    _save_plot(fig, output_dir, "convergence")


def _clustered_rows(
    train: pd.DataFrame, val: pd.DataFrame, model: EMeans, val_labels: np.ndarray
) -> pd.DataFrame:
    clustered = pd.concat(
        [
            train.assign(split="train", cluster=model.labels_),
            val.assign(split="validation", cluster=val_labels),
        ]
    ).sort_index()
    return clustered.rename_axis("source_row").reset_index()


def main() -> None:
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--n-clusters", type=int, nargs="+", default=N_CLUSTERS)
    parser.add_argument("--batch-size", type=int, help="Override the automatic batch size.")
    parser.add_argument("--decay", type=float, help="Override the initial EMA decay in [0, 1).")
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=SEED)
    parser.add_argument(
        "--selection-metric",
        choices=SELECTION_CRITERIA,
        default="silhouette",
        help="Rank complete, nondegenerate validation partitions by this metric.",
    )
    args = parser.parse_args()

    _, (train, val, _), feature_groups = data_loader.load_phase1_data(args.data)
    preprocessor = data_loader.build_preprocessor(feature_groups)
    X_train = preprocessor.fit_transform(train)
    X_val = preprocessor.transform(val)
    print(f"Phase 1 feature matrices. Training {X_train.shape}, validation {X_val.shape}.")

    silhouette_rows = _sample_indices(len(val), 5000, args.random_state)
    X_silhouette = X_val[silhouette_rows]
    X_supplementary, supplementary_rows = _supplementary_data(X_val, args.random_state)
    records = []
    selected_model = None
    selected_labels = None
    selected_index = None
    selected_rank = -np.inf
    candidates = sorted(set(args.n_clusters))
    metric_column = METRICS[args.selection_metric][0]
    for k in candidates:
        model = EMeans(
            k,
            batch_size=args.batch_size,
            decay=args.decay,
            max_epochs=args.max_epochs,
            random_state=args.random_state,
        )
        tick = perf_counter()
        model.fit(X_train)
        training_time = perf_counter() - tick
        tick = perf_counter()
        labels, losses = model.predict_with_loss(X_val)
        prediction_time = perf_counter() - tick
        counts = np.bincount(labels, minlength=k)
        train_counts = np.bincount(model.labels_, minlength=k)
        populated = np.count_nonzero(counts)
        record = {
            "n_clusters": k,
            "n_clusters_found": populated,
            "train_n_clusters_found": np.count_nonzero(train_counts),
            "n_train": len(train),
            "n_evaluated": len(val),
            "evaluation_split": "validation",
            "batch_size": model.batch_size_,
            "decay": model.decay_,
            "max_epochs": args.max_epochs,
            "random_state": args.random_state,
            "selection_metric": metric_column,
            "silhouette_n_samples": len(silhouette_rows),
            "supplementary_n_samples": len(supplementary_rows),
            "silhouette_score": np.nan,
            "calinski_harabasz_score": np.nan,
            "davies_bouldin_score": np.nan,
            "inertia": model.inertia_,
            "validation_inertia": float(losses.sum()),
            "mean_squared_loss": float(losses.mean()),
            "train_mean_squared_loss": model.inertia_ / len(train),
            "cluster_counts": json.dumps(counts.tolist()),
            "cluster_proportions": json.dumps((counts / len(val)).tolist()),
            "train_cluster_counts": json.dumps(train_counts.tolist()),
            "train_cluster_proportions": json.dumps((train_counts / len(train)).tolist()),
            "training_time": training_time,
            "prediction_time": prediction_time,
            "n_iter": model.n_iter_,
            "n_steps": model.n_steps_,
            "n_revived": model.n_revived_,
        }
        if _valid_metric_labels(labels):
            sampled_labels = labels[silhouette_rows]
            if _valid_metric_labels(sampled_labels):
                record["silhouette_score"] = silhouette_score(X_silhouette, sampled_labels)
            sampled_labels = labels[supplementary_rows]
            if _valid_metric_labels(sampled_labels):
                record["calinski_harabasz_score"] = calinski_harabasz_score(
                    X_supplementary, sampled_labels
                )
                record["davies_bouldin_score"] = davies_bouldin_score(
                    X_supplementary, sampled_labels
                )
        score = float(record[metric_column])
        rank = -score if args.selection_metric == "davies_bouldin" else score
        eligible = (
            _valid_metric_labels(labels)
            and _valid_metric_labels(model.labels_)
            and min(counts.min(), train_counts.min()) > 0
            and np.isfinite(score)
        )
        record["eligible_for_selection"] = eligible
        if len(candidates) == 1 or (eligible and rank > selected_rank):
            selected_model, selected_labels = model, labels
            selected_index, selected_rank = len(records), rank
        records.append(record)
        print(
            f"k={k}: {populated} validation clusters, silhouette={record['silhouette_score']:.5f}"
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    results["is_best_model"] = results.index == selected_index
    results.to_csv(output_dir / "emeans_results.csv", index=False)
    if selected_model is None:
        raise SystemExit("No eligible validation configuration. See emeans_results.csv.")

    joblib.dump(selected_model, output_dir / "best_emeans_model.pkl")
    clustered = _clustered_rows(train, val, selected_model, selected_labels)
    clustered.to_csv(output_dir / "emeans_clustered.csv", index=False)
    _plot_metrics(results, results.loc[selected_index], output_dir)
    _plot_selected(selected_model, X_train, X_val, selected_labels, args.random_state, output_dir)
    if len(candidates) == 1:
        print(f"Saved the requested k={selected_model.n_clusters} configuration.")
    else:
        print(f"Selected k={selected_model.n_clusters} using validation {args.selection_metric}.")
    print(f"Saved outputs to {output_dir} in {perf_counter() - started:.2f} seconds.")


if __name__ == "__main__":
    main()
