"""Unified score-only logging system for all clustering models into logs/raghads.csv.

Records only model evaluation scores, timing, and hyperparameters — never raw booking data.

Usage:
    # Sync existing baseline/tuned score summaries from all clustering models into logs/raghads.csv:
    python src/hotel_booking/clustering/score_logger.py
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import ROOT

RAGHADS_CSV_PATH = ROOT / "logs" / "samy.csv"
CLUSTERING_OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"

LOG_COLUMNS = [
    "timestamp",
    "model",
    "variant",
    "split",
    "n_clusters",
    "cv_silhouette",
    "val_silhouette",
    "val_davies_bouldin",
    "val_calinski_harabasz",
    "min_cluster_pct",
    "fit_time_sec",
    "tuning_time_sec",
    "extra_metrics",
    "hyperparameters",
    "source_script",
]


def _clean_number(value: Any, digits: int = 4) -> float | None:
    """Convert numeric values to rounded floats and NaN/None to None."""
    if value is None:
        return None
    try:
        num = float(value)
    except TypeError, ValueError:
        return None
    if not np.isfinite(num):
        return None
    return round(num, digits)


def _to_json(mapping: dict[str, Any] | None) -> str:
    """Serialize compact JSON for hyperparameters or extra metrics (no raw data)."""
    if not mapping:
        return "{}"
    cleaned: dict[str, Any] = {}
    for k, v in mapping.items():
        if isinstance(v, (np.integer,)):
            cleaned[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            cleaned[k] = None if not np.isfinite(float(v)) else round(float(v), 6)
        elif pd.isna(v):
            cleaned[k] = None
        else:
            cleaned[k] = v
    return json.dumps(cleaned, sort_keys=True)


def log_model_score(
    *,
    model: str,
    variant: str,
    n_clusters: int | float | None,
    val_silhouette: float | None,
    val_davies_bouldin: float | None = None,
    val_calinski_harabasz: float | None = None,
    cv_silhouette: float | None = None,
    min_cluster_pct: float | None = None,
    fit_time_sec: float | None = None,
    tuning_time_sec: float | None = None,
    extra_metrics: dict[str, Any] | None = None,
    hyperparameters: dict[str, Any] | None = None,
    split: str = "validation_20pct",
    source_script: str = "",
    log_path: Path = RAGHADS_CSV_PATH,
) -> Path:
    """Append a single model score summary row to logs/raghads.csv (no actual data)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": str(model),
        "variant": str(variant),
        "split": str(split),
        "n_clusters": None if n_clusters is None or pd.isna(n_clusters) else int(n_clusters),
        "cv_silhouette": _clean_number(cv_silhouette, 4),
        "val_silhouette": _clean_number(val_silhouette, 4),
        "val_davies_bouldin": _clean_number(val_davies_bouldin, 4),
        "val_calinski_harabasz": _clean_number(val_calinski_harabasz, 2),
        "min_cluster_pct": _clean_number(min_cluster_pct, 2),
        "fit_time_sec": _clean_number(fit_time_sec, 4),
        "tuning_time_sec": _clean_number(tuning_time_sec, 2),
        "extra_metrics": _to_json(extra_metrics),
        "hyperparameters": _to_json(hyperparameters),
        "source_script": str(source_script),
    }

    file_exists_and_nonempty = log_path.exists() and log_path.stat().st_size > 0
    if file_exists_and_nonempty:
        # Ensure a trailing newline if the file was manually edited, so the new row never merges onto the last line
        with log_path.open("rb+") as fh:
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                fh.write(b"\n")

    row_df = pd.DataFrame([row], columns=LOG_COLUMNS)
    row_df.to_csv(
        log_path,
        mode="a",
        header=not file_exists_and_nonempty,
        index=False,
    )
    return log_path


def _extract_existing_rows(outputs_dir: Path = CLUSTERING_OUTPUTS_DIR) -> list[dict[str, Any]]:
    """Collect existing score-only summaries from saved clustering experiment CSVs."""
    entries: list[dict[str, Any]] = []

    # 1. K-Means (Optuna)
    km_csv = outputs_dir / "kmeans_optuna" / "baseline_vs_tuned_kmeans.csv"
    if km_csv.exists():
        for row in pd.read_csv(km_csv).to_dict(orient="records"):
            entries.append(
                dict(
                    model="K-Means",
                    variant=row["variant"],
                    n_clusters=row["n_clusters"],
                    cv_silhouette=row.get("cv_silhouette_mean"),
                    val_silhouette=row.get("val_silhouette"),
                    val_davies_bouldin=row.get("val_davies_bouldin"),
                    val_calinski_harabasz=row.get("val_calinski_harabasz"),
                    min_cluster_pct=row.get("min_cluster_pct"),
                    fit_time_sec=row.get("fit_time_sec"),
                    tuning_time_sec=row.get("tuning_time_sec"),
                    extra_metrics={"val_inertia_per_sample": row.get("val_inertia_per_sample")},
                    hyperparameters={
                        "init": row.get("init"),
                        "n_init": row.get("n_init"),
                        "max_iter": row.get("max_iter"),
                        "tol": row.get("tol"),
                        "algorithm": row.get("algorithm"),
                    },
                    source_script="run_kmeans_optuna.py",
                )
            )

    # 2. Agglomerative (Optuna)
    agg_csv = outputs_dir / "agglomerative_optuna" / "baseline_vs_tuned_agglomerative.csv"
    if agg_csv.exists():
        for row in pd.read_csv(agg_csv).to_dict(orient="records"):
            entries.append(
                dict(
                    model="Agglomerative",
                    variant=row["variant"],
                    n_clusters=row["n_clusters"],
                    cv_silhouette=row.get("cv_silhouette_mean"),
                    val_silhouette=row.get("val_silhouette"),
                    val_davies_bouldin=row.get("val_davies_bouldin"),
                    val_calinski_harabasz=row.get("val_calinski_harabasz"),
                    min_cluster_pct=row.get("min_cluster_pct"),
                    fit_time_sec=row.get("fit_time_sec"),
                    tuning_time_sec=row.get("tuning_time_sec"),
                    extra_metrics={"sample_silhouette": row.get("sample_silhouette")},
                    hyperparameters={
                        "linkage": row.get("linkage"),
                        "metric": row.get("metric"),
                        "sample_size": row.get("sample_size"),
                        "connectivity_neighbors": row.get("connectivity_neighbors"),
                    },
                    source_script="run_agglomerative_optuna.py",
                )
            )

    # 3. GMM (Optuna — preferred; also check gmm_tuned if present)
    gmm_opt_csv = outputs_dir / "gmm_optuna" / "baseline_vs_tuned_gmm.csv"
    if gmm_opt_csv.exists():
        for row in pd.read_csv(gmm_opt_csv).to_dict(orient="records"):
            entries.append(
                dict(
                    model="GMM",
                    variant=row["variant"],
                    n_clusters=row["n_components"],
                    cv_silhouette=row.get("cv_silhouette_mean"),
                    val_silhouette=row.get("val_silhouette"),
                    val_davies_bouldin=row.get("val_davies_bouldin"),
                    val_calinski_harabasz=row.get("val_calinski_harabasz"),
                    min_cluster_pct=row.get("min_cluster_pct"),
                    fit_time_sec=row.get("fit_time_sec"),
                    tuning_time_sec=row.get("tuning_time_sec"),
                    extra_metrics={
                        "val_bic": row.get("val_bic"),
                        "val_log_likelihood": row.get("val_log_likelihood"),
                        "mean_max_prob": row.get("mean_max_prob"),
                    },
                    hyperparameters={
                        "covariance_type": row.get("covariance_type"),
                        "reg_covar": row.get("reg_covar"),
                        "init_params": row.get("init_params"),
                        "n_init": row.get("n_init"),
                        "max_iter": row.get("max_iter"),
                        "tol": row.get("tol"),
                    },
                    source_script="run_gmm_optuna.py",
                )
            )

    gmm_tuned_csv = outputs_dir / "gmm_tuned" / "gmm_baseline_vs_tuned.csv"
    if gmm_tuned_csv.exists():
        df_gt = pd.read_csv(gmm_tuned_csv)
        df_gt = df_gt[df_gt["split"] == "validation_20pct"]
        for row in df_gt.to_dict(orient="records"):
            entries.append(
                dict(
                    model="GMM",
                    variant=row["model"],
                    split=row["split"],
                    n_clusters=row["n_components"],
                    cv_silhouette=None,
                    val_silhouette=row.get("silhouette"),
                    val_davies_bouldin=row.get("davies_bouldin"),
                    val_calinski_harabasz=row.get("calinski_harabasz"),
                    min_cluster_pct=row.get("min_cluster_pct"),
                    fit_time_sec=row.get("fit_time_sec"),
                    tuning_time_sec=None,
                    extra_metrics={
                        "avg_log_likelihood": row.get("avg_log_likelihood"),
                        "train_bic": row.get("train_bic"),
                    },
                    hyperparameters={
                        "feature_space": row.get("feature_space"),
                        "covariance_type": row.get("covariance_type"),
                        "reg_covar": row.get("reg_covar"),
                        "init_params": row.get("init_params"),
                        "n_init": row.get("n_init"),
                        "tol": row.get("tol"),
                    },
                    source_script="run_gmm_tuning.py",
                )
            )

    # 4. HDBSCAN (Optuna)
    hdb_csv = outputs_dir / "hdbscan_optuna" / "baseline_vs_tuned_hdbscan.csv"
    if hdb_csv.exists():
        for row in pd.read_csv(hdb_csv).to_dict(orient="records"):
            entries.append(
                dict(
                    model="HDBSCAN",
                    variant=row["variant"],
                    n_clusters=row["n_clusters"],
                    cv_silhouette=row.get("cv_silhouette_mean"),
                    val_silhouette=row.get("val_silhouette"),
                    val_davies_bouldin=row.get("val_davies_bouldin"),
                    val_calinski_harabasz=row.get("val_calinski_harabasz"),
                    min_cluster_pct=row.get("min_cluster_pct"),
                    fit_time_sec=row.get("fit_time_sec"),
                    tuning_time_sec=row.get("tuning_time_sec"),
                    extra_metrics={
                        "sample_silhouette": row.get("sample_silhouette"),
                        "sample_noise_pct": row.get("sample_noise_pct"),
                    },
                    hyperparameters={
                        "min_cluster_size": row.get("min_cluster_size"),
                        "min_samples": row.get("min_samples"),
                        "cluster_selection_method": row.get("cluster_selection_method"),
                        "metric": row.get("metric"),
                        "alpha": row.get("alpha"),
                        "sample_size": row.get("sample_size"),
                    },
                    source_script="run_hdbscan_optuna.py",
                )
            )

    # 5. E-Means (Optuna)
    em_csv = outputs_dir / "emeans_optuna" / "baseline_vs_tuned_emeans.csv"
    if em_csv.exists():
        for row in pd.read_csv(em_csv).to_dict(orient="records"):
            min_pct = None
            raw_props = row.get("val_cluster_proportions")
            if isinstance(raw_props, str):
                try:
                    props = json.loads(raw_props)
                    if props:
                        min_pct = 100.0 * min(props)
                except json.JSONDecodeError:
                    min_pct = None
            entries.append(
                dict(
                    model="E-Means",
                    variant=row["variant"],
                    n_clusters=row["n_clusters"],
                    cv_silhouette=row.get("cv_silhouette_mean"),
                    val_silhouette=row.get("val_silhouette"),
                    val_davies_bouldin=row.get("val_davies_bouldin"),
                    val_calinski_harabasz=row.get("val_calinski_harabasz"),
                    min_cluster_pct=min_pct,
                    fit_time_sec=row.get("fit_time_sec"),
                    tuning_time_sec=row.get("tuning_time_sec"),
                    extra_metrics={
                        "val_mean_squared_loss": row.get("val_mean_squared_loss"),
                        "prediction_time_sec": row.get("prediction_time_sec"),
                    },
                    hyperparameters={
                        "batch_size": row.get("batch_size"),
                        "decay": row.get("decay"),
                        "max_epochs": row.get("max_epochs"),
                    },
                    source_script="run_emeans_optuna.py",
                )
            )

    return entries


def sync_all_model_scores(
    *,
    outputs_dir: Path = CLUSTERING_OUTPUTS_DIR,
    log_path: Path = RAGHADS_CSV_PATH,
    reset: bool = False,
) -> pd.DataFrame:
    """Populate logs/raghads.csv from existing saved model score CSVs."""
    log_path = Path(log_path)
    if reset and log_path.exists():
        log_path.unlink()

    entries = _extract_existing_rows(outputs_dir)
    for entry in entries:
        log_model_score(**entry, log_path=log_path)

    return pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=LOG_COLUMNS)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Sync clustering model scores into logs/raghads.csv."
    )
    parser.add_argument(
        "--reset", action="store_true", help="Rebuild logs/raghads.csv from scratch."
    )
    parser.add_argument("--output", type=Path, default=RAGHADS_CSV_PATH)
    args = parser.parse_args()

    df_log = sync_all_model_scores(log_path=args.output, reset=args.reset)
    print(f"Logged {len(df_log)} model score rows to: {args.output.resolve()}\n")
    cols = [
        "model",
        "variant",
        "n_clusters",
        "cv_silhouette",
        "val_silhouette",
        "val_davies_bouldin",
        "val_calinski_harabasz",
        "min_cluster_pct",
        "fit_time_sec",
        "tuning_time_sec",
        "source_script",
    ]
    print(df_log[cols].to_string(index=False))
