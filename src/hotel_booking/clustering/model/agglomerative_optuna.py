"""Separate Optuna hyperparameter tuning and inference module for Agglomerative clustering.

This module intentionally does not modify any existing Agglomerative or shared files.
All hyperparameter selection uses strictly unsupervised criteria (Silhouette score
with a minimum cluster-share safeguard) inside cross-validation on the training split.
"""

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import KFold
from sklearn.neighbors import kneighbors_graph
from sklearn.pipeline import Pipeline

from hotel_booking.clustering.config import N_SAMPLE, SEED, USE_ADR
from hotel_booking.clustering.preprocessing.data_loader import (
    FeatureGroups,
    as_dense_float,
    build_preprocessor,
    engineer_features,
)

OPTUNA_AGG_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "agglomerative_optuna"
OPTUNA_AGG_MODEL_PATH = OPTUNA_AGG_OUTPUT_DIR / "agglomerative_optuna_model.pkl"

VALID_LINKAGE_METRICS: tuple[str, ...] = (
    "ward__euclidean",
    "complete__euclidean",
    "complete__manhattan",
    "complete__cosine",
    "average__euclidean",
    "average__manhattan",
    "average__cosine",
)

BASELINE_AGGLOMERATIVE_PARAMS: dict[str, Any] = {
    "n_clusters": 4,
    "linkage": "ward",
    "metric": "euclidean",
    "sample_size": N_SAMPLE,
    "connectivity_neighbors": 0,
}


def parse_linkage_metric(combo: str) -> tuple[str, str]:
    """Split a 'linkage__metric' choice string into (linkage, metric)."""
    linkage_name, metric_name = combo.split("__", maxsplit=1)
    return linkage_name, metric_name


def _cdist_metric(metric: str) -> str:
    """Map sklearn Agglomerative metric names to scipy.spatial.distance.cdist names."""
    if metric == "manhattan":
        return "cityblock"
    return metric


class AgglomerativeCentroidModel(BaseEstimator, ClusterMixin):
    """Sklearn-compatible Agglomerative clustering with nearest-centroid out-of-sample predict.

    Hierarchical clustering is O(n^2) and has no native predict() method. This estimator
    fits AgglomerativeClustering on a deterministic training subsample and assigns unseen
    bookings to the nearest training-cluster centroid (consistent with validation.py).
    """

    def __init__(
        self,
        n_clusters: int = 4,
        linkage: str = "ward",
        metric: str = "euclidean",
        sample_size: int = N_SAMPLE,
        connectivity_neighbors: int = 0,
        random_state: int = SEED,
    ):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.metric = metric
        self.sample_size = sample_size
        self.connectivity_neighbors = connectivity_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        X_arr = as_dense_float(X)
        rng = np.random.default_rng(self.random_state)
        n_sub = min(int(self.sample_size), len(X_arr))
        sample_idx = np.sort(rng.choice(len(X_arr), size=n_sub, replace=False))
        X_sub = X_arr[sample_idx]

        connectivity = None
        if int(self.connectivity_neighbors) > 0:
            n_nb = min(int(self.connectivity_neighbors), max(2, n_sub - 1))
            connectivity = kneighbors_graph(
                X_sub,
                n_neighbors=n_nb,
                metric=self.metric,
                include_self=False,
            )

        agg = AgglomerativeClustering(
            n_clusters=int(self.n_clusters),
            linkage=self.linkage,
            metric=self.metric,
            connectivity=connectivity,
        )
        sub_labels = agg.fit_predict(X_sub)

        unique_ids = np.unique(sub_labels)
        centers = np.vstack([X_sub[sub_labels == c].mean(axis=0) for c in unique_ids])

        self.cluster_ids_ = unique_ids
        self.cluster_centers_ = centers
        self.sample_indices_ = sample_idx
        self.sample_labels_ = sub_labels
        self.n_features_in_ = X_arr.shape[1]

        if 2 <= len(unique_ids) < len(X_sub):
            self.sample_silhouette_ = float(silhouette_score(X_sub, sub_labels))
        else:
            self.sample_silhouette_ = float("nan")
        return self

    def predict(self, X) -> np.ndarray:
        X_arr = as_dense_float(X)
        dist_metric = _cdist_metric(self.metric)
        dists = cdist(X_arr, self.cluster_centers_, metric=dist_metric)
        dists = np.nan_to_num(dists, nan=np.inf, posinf=np.inf)
        return self.cluster_ids_[np.argmin(dists, axis=1)]


def build_tuned_agglomerative(
    feature_groups: FeatureGroups,
    *,
    n_clusters: int,
    linkage: str = "ward",
    metric: str = "euclidean",
    sample_size: int = N_SAMPLE,
    connectivity_neighbors: int = 0,
    random_state: int = SEED,
) -> Pipeline:
    """Build a standalone sklearn Pipeline pairing shared preprocessing with Agglomerative."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_groups)),
            (
                "agglomerative",
                AgglomerativeCentroidModel(
                    n_clusters=n_clusters,
                    linkage=linkage,
                    metric=metric,
                    sample_size=sample_size,
                    connectivity_neighbors=connectivity_neighbors,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_agglomerative_pipeline(
    pipeline: Pipeline,
    X_eval_df: pd.DataFrame,
    *,
    silhouette_sample_size: int = 3000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate a fitted Agglomerative pipeline on unseen data using unsupervised metrics."""
    preprocessor = pipeline.named_steps["preprocessor"]
    agg_model: AgglomerativeCentroidModel = pipeline.named_steps["agglomerative"]

    X_proc = as_dense_float(preprocessor.transform(X_eval_df))
    labels = agg_model.predict(X_proc)

    uniq, counts = np.unique(labels, return_counts=True)
    n_found = len(uniq)
    min_share_pct = float(100.0 * counts.min() / counts.sum())
    max_share_pct = float(100.0 * counts.max() / counts.sum())

    if 2 <= n_found < len(X_proc):
        sil = float(
            silhouette_score(
                X_proc,
                labels,
                sample_size=min(silhouette_sample_size, len(X_proc)),
                random_state=seed,
            )
        )
        db = float(davies_bouldin_score(X_proc, labels))
        ch = float(calinski_harabasz_score(X_proc, labels))
    else:
        sil = float("nan")
        db = float("nan")
        ch = float("nan")

    return {
        "n_clusters_found": int(n_found),
        "sample_silhouette": float(agg_model.sample_silhouette_),
        "val_silhouette": sil,
        "val_davies_bouldin": db,
        "val_calinski_harabasz": ch,
        "min_cluster_pct": min_share_pct,
        "max_cluster_pct": max_share_pct,
        "cluster_sizes": {int(u): int(c) for u, c in zip(uniq, counts)},
        "labels": labels,
        "X_processed": X_proc,
    }


def _prepare_cv_folds(
    df_train: pd.DataFrame,
    feature_groups: FeatureGroups,
    cv_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pre-fit fold preprocessors strictly inside each training fold (zero fold leakage)."""
    features = feature_groups.all_features
    df_reset = df_train.reset_index(drop=True)
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in kf.split(df_reset):
        tr_part = df_reset.iloc[tr_idx]
        va_part = df_reset.iloc[va_idx]
        if "ADR_clipped" in features and "ADR" in df_reset.columns:
            cap = float(tr_part["ADR"].quantile(0.99))
            tr_part = tr_part.assign(ADR_clipped=tr_part["ADR"].clip(lower=0, upper=cap))
            va_part = va_part.assign(ADR_clipped=va_part["ADR"].clip(lower=0, upper=cap))
        prep = build_preprocessor(feature_groups)
        X_tr = as_dense_float(prep.fit_transform(tr_part[features]))
        X_va = as_dense_float(prep.transform(va_part[features]))
        folds.append((X_tr, X_va))
    return folds


def tune_agglomerative_with_optuna(
    df_train: pd.DataFrame,
    feature_groups: FeatureGroups,
    *,
    n_trials: int = 40,
    cv_splits: int = 3,
    k_min: int = 2,
    k_max: int = 10,
    sample_sizes: tuple[int, ...] = (1500, 2000, 3000),
    connectivity_options: tuple[int, ...] = (0, 10, 20, 30, 50),
    min_cluster_share: float = 0.05,
    silhouette_sample_size: int = 3000,
    seed: int = SEED,
) -> tuple[optuna.Study, dict[str, Any], pd.DataFrame, float]:
    """Optimize Agglomerative hyperparameters with Optuna using unsupervised CV Silhouette."""
    folds = _prepare_cv_folds(df_train, feature_groups, cv_splits=cv_splits, seed=seed)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        study_name="agglomerative_unsupervised_optuna",
        direction="maximize",
        sampler=sampler,
    )

    def objective(trial: optuna.Trial) -> float:
        n_clusters = trial.suggest_int("n_clusters", k_min, k_max)
        combo = trial.suggest_categorical("linkage_metric", list(VALID_LINKAGE_METRICS))
        linkage_name, metric_name = parse_linkage_metric(combo)
        sample_size = trial.suggest_categorical("sample_size", list(sample_sizes))
        conn_k = trial.suggest_categorical("connectivity_neighbors", list(connectivity_options))

        fold_sils: list[float] = []
        fold_sample_sils: list[float] = []
        fold_dbs: list[float] = []
        fold_chs: list[float] = []
        fold_min_shares: list[float] = []
        fold_fit_times: list[float] = []

        for fold_idx, (X_tr, X_va) in enumerate(folds):
            t0 = time.perf_counter()
            model = AgglomerativeCentroidModel(
                n_clusters=n_clusters,
                linkage=linkage_name,
                metric=metric_name,
                sample_size=sample_size,
                connectivity_neighbors=conn_k,
                random_state=seed + fold_idx,
            )
            model.fit(X_tr)
            fold_fit_times.append(time.perf_counter() - t0)

            labels = model.predict(X_va)
            uniq, counts = np.unique(labels, return_counts=True)
            if len(uniq) < 2 or len(uniq) >= len(X_va):
                return -1.0

            min_share = float(counts.min() / counts.sum())
            fold_min_shares.append(min_share)

            sil = float(
                silhouette_score(
                    X_va,
                    labels,
                    sample_size=min(silhouette_sample_size, len(X_va)),
                    random_state=seed,
                )
            )
            db = float(davies_bouldin_score(X_va, labels))
            ch = float(calinski_harabasz_score(X_va, labels))

            fold_sils.append(sil)
            fold_sample_sils.append(float(model.sample_silhouette_))
            fold_dbs.append(db)
            fold_chs.append(ch)

        mean_sil = float(np.mean(fold_sils))
        std_sil = float(np.std(fold_sils))
        mean_sample_sil = float(np.nanmean(fold_sample_sils))
        mean_db = float(np.mean(fold_dbs))
        mean_ch = float(np.mean(fold_chs))
        worst_min_share = float(np.min(fold_min_shares))

        trial.set_user_attr("linkage", linkage_name)
        trial.set_user_attr("metric", metric_name)
        trial.set_user_attr("cv_silhouette_mean", mean_sil)
        trial.set_user_attr("cv_silhouette_std", std_sil)
        trial.set_user_attr("cv_sample_silhouette_mean", mean_sample_sil)
        trial.set_user_attr("cv_davies_bouldin_mean", mean_db)
        trial.set_user_attr("cv_calinski_harabasz_mean", mean_ch)
        trial.set_user_attr("cv_min_cluster_pct", round(100.0 * worst_min_share, 2))
        trial.set_user_attr("mean_fold_fit_sec", round(float(np.mean(fold_fit_times)), 4))
        trial.set_user_attr("balanced", worst_min_share >= min_cluster_share)

        if worst_min_share < min_cluster_share:
            return mean_sil - 1.0
        return mean_sil

    t_start = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    tuning_seconds = time.perf_counter() - t_start

    raw_best = dict(study.best_params)
    best_linkage, best_metric = parse_linkage_metric(raw_best["linkage_metric"])
    best_params: dict[str, Any] = {
        "n_clusters": int(raw_best["n_clusters"]),
        "linkage": best_linkage,
        "metric": best_metric,
        "sample_size": int(raw_best["sample_size"]),
        "connectivity_neighbors": int(raw_best["connectivity_neighbors"]),
    }

    records: list[dict[str, Any]] = []
    for t in study.trials:
        row: dict[str, Any] = {
            "trial_number": t.number,
            "state": t.state.name,
            "objective_value": t.value,
            **t.params,
            **t.user_attrs,
            "duration_sec": (
                None if t.duration is None else round(t.duration.total_seconds(), 4)
            ),
        }
        records.append(row)

    trials_df = pd.DataFrame(records).sort_values("trial_number").reset_index(drop=True)
    return study, best_params, trials_df, float(tuning_seconds)


def build_cluster_profiles(df_eval: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Summarize clusters on booking attributes + post-hoc ADR and IsCanceled."""
    d = df_eval.copy().reset_index(drop=True)
    d["Cluster"] = labels

    agg_spec: dict[str, tuple[str, Any]] = {
        "n_bookings": ("Cluster", "size"),
        "LeadTime_mean": ("LeadTime", "mean"),
        "TotalNights_mean": ("TotalNights", "mean"),
        "HasWeekend_pct": ("HasWeekend", lambda s: 100.0 * s.mean()),
        "HasSpecialReq_pct": ("HasSpecialReq", lambda s: 100.0 * s.mean()),
    }
    if "TotalGuests" in d.columns:
        agg_spec["TotalGuests_mean"] = ("TotalGuests", "mean")
    if "TotalOfSpecialRequests" in d.columns:
        agg_spec["SpecialRequests_mean"] = ("TotalOfSpecialRequests", "mean")
    if "ADR" in d.columns:
        agg_spec["ADR_mean_posthoc"] = ("ADR", "mean")
    if "IsCanceled" in d.columns:
        agg_spec["CancelRate_pct_posthoc"] = ("IsCanceled", lambda s: 100.0 * s.mean())

    profile = d.groupby("Cluster").agg(**agg_spec)
    profile.insert(1, "share_pct", (100.0 * profile["n_bookings"] / len(d)).round(2))
    for col in profile.columns:
        if col != "n_bookings":
            profile[col] = profile[col].round(2)
    return profile.reset_index()


def save_tuned_agglomerative_artifact(
    pipeline: Pipeline,
    *,
    feature_names: list[str],
    best_params: dict[str, Any],
    use_adr: bool = USE_ADR,
    model_path: Path = OPTUNA_AGG_MODEL_PATH,
) -> Path:
    """Persist the fitted tuned Agglomerative pipeline and metadata for inference."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": pipeline,
        "feature_names": list(feature_names),
        "best_params": dict(best_params),
        "use_adr": use_adr,
    }
    joblib.dump(payload, model_path)
    return model_path


def predict_tuned_agglomerative(
    new_data: pd.DataFrame,
    model_path: Path = OPTUNA_AGG_MODEL_PATH,
) -> pd.Series:
    """Load the saved Optuna-tuned Agglomerative pipeline and predict without retraining."""
    saved = joblib.load(model_path)
    pipeline: Pipeline = saved["pipeline"]
    feature_names: list[str] = saved["feature_names"]
    use_adr: bool = saved.get("use_adr", USE_ADR)

    data = new_data
    if any(col not in data.columns for col in feature_names):
        data = engineer_features(data, use_adr=use_adr)

    labels = pipeline.predict(data[feature_names])
    return pd.Series(labels, index=new_data.index, name="Cluster")
