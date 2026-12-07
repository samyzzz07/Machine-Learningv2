"""Separate Optuna hyperparameter tuning and inference module for HDBSCAN clustering.

Uses scikit-learn's built-in sklearn.cluster.HDBSCAN and intentionally does not modify
any existing HDBSCAN or shared files. All hyperparameter selection uses strictly
unsupervised criteria (Silhouette score with anti-fragmentation and noise guardrails)
inside cross-validation on the training split.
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
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from hotel_booking.clustering.config import SEED, USE_ADR
from hotel_booking.clustering.preprocessing.data_loader import (
    FeatureGroups,
    as_dense_float,
    build_preprocessor,
    engineer_features,
)

OPTUNA_HDBSCAN_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "hdbscan_optuna"
OPTUNA_HDBSCAN_MODEL_PATH = OPTUNA_HDBSCAN_OUTPUT_DIR / "hdbscan_optuna_model.pkl"

BASELINE_HDBSCAN_PARAMS: dict[str, Any] = {
    "min_cluster_size_frac": 0.04,
    "min_samples": 15,
    "cluster_selection_method": "eom",
    "metric": "euclidean",
    "alpha": 1.0,
    "sample_size": 5000,
}


def _cdist_metric(metric: str) -> str:
    """Map sklearn HDBSCAN metric names to scipy.spatial.distance.cdist names."""
    if metric == "manhattan":
        return "cityblock"
    return metric


class HDBSCANCentroidModel(BaseEstimator, ClusterMixin):
    """Sklearn-compatible HDBSCAN wrapper with nearest-centroid out-of-sample predict.

    Fits sklearn.cluster.HDBSCAN on a deterministic training subsample, computes the
    centroid of each discovered non-noise cluster, and assigns unseen bookings to the
    nearest training-cluster centroid (consistent with agglomerative_optuna.py).
    """

    def __init__(
        self,
        min_cluster_size_frac: float = 0.06,
        min_samples: int = 30,
        cluster_selection_method: str = "eom",
        metric: str = "euclidean",
        alpha: float = 1.0,
        sample_size: int = 5000,
        random_state: int = SEED,
    ):
        self.min_cluster_size_frac = min_cluster_size_frac
        self.min_samples = min_samples
        self.cluster_selection_method = cluster_selection_method
        self.metric = metric
        self.alpha = alpha
        self.sample_size = sample_size
        self.random_state = random_state

    def fit(self, X, y=None):
        X_arr = as_dense_float(X)
        rng = np.random.default_rng(self.random_state)
        n_sub = min(int(self.sample_size), len(X_arr))
        sample_idx = np.sort(rng.choice(len(X_arr), size=n_sub, replace=False))
        X_sub = X_arr[sample_idx]

        mcs = max(20, int(round(n_sub * float(self.min_cluster_size_frac))))
        mcs = min(mcs, max(2, n_sub - 1))
        ms = min(max(2, int(self.min_samples)), mcs)

        model = HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            metric=self.metric,
            cluster_selection_method=self.cluster_selection_method,
            alpha=float(self.alpha),
            copy=True,
        )
        sub_labels = model.fit_predict(X_sub)

        valid_mask = sub_labels != -1
        unique_ids = np.unique(sub_labels[valid_mask])

        self.effective_min_cluster_size_ = int(mcs)
        self.effective_min_samples_ = int(ms)
        self.sample_indices_ = sample_idx
        self.sample_labels_ = sub_labels
        self.sample_noise_pct_ = float(100.0 * np.mean(sub_labels == -1))
        self.n_clusters_ = int(len(unique_ids))
        self.cluster_ids_ = unique_ids
        self.n_features_in_ = X_arr.shape[1]

        if len(unique_ids) > 0:
            self.cluster_centers_ = np.vstack(
                [X_sub[sub_labels == c].mean(axis=0) for c in unique_ids]
            )
        else:
            self.cluster_centers_ = np.empty((0, X_arr.shape[1]), dtype=float)

        if 2 <= len(unique_ids) < int(valid_mask.sum()):
            self.sample_silhouette_ = float(
                silhouette_score(
                    X_sub[valid_mask],
                    sub_labels[valid_mask],
                    sample_size=min(3000, int(valid_mask.sum())),
                    random_state=self.random_state,
                )
            )
        else:
            self.sample_silhouette_ = float("nan")
        return self

    def predict(self, X) -> np.ndarray:
        X_arr = as_dense_float(X)
        if len(self.cluster_ids_) == 0:
            return np.full(len(X_arr), -1, dtype=int)
        dists = cdist(X_arr, self.cluster_centers_, metric=_cdist_metric(self.metric))
        dists = np.nan_to_num(dists, nan=np.inf, posinf=np.inf)
        return self.cluster_ids_[np.argmin(dists, axis=1)]


def build_tuned_hdbscan(
    feature_groups: FeatureGroups,
    *,
    min_cluster_size_frac: float = 0.06,
    min_samples: int = 30,
    cluster_selection_method: str = "eom",
    metric: str = "euclidean",
    alpha: float = 1.0,
    sample_size: int = 5000,
    random_state: int = SEED,
) -> Pipeline:
    """Build a standalone sklearn Pipeline pairing shared preprocessing with HDBSCAN."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_groups)),
            (
                "hdbscan",
                HDBSCANCentroidModel(
                    min_cluster_size_frac=min_cluster_size_frac,
                    min_samples=min_samples,
                    cluster_selection_method=cluster_selection_method,
                    metric=metric,
                    alpha=alpha,
                    sample_size=sample_size,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_hdbscan_pipeline(
    pipeline: Pipeline,
    X_eval_df: pd.DataFrame,
    *,
    silhouette_sample_size: int = 3000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate a fitted HDBSCAN pipeline on unseen data using unsupervised metrics."""
    preprocessor = pipeline.named_steps["preprocessor"]
    hdb_model: HDBSCANCentroidModel = pipeline.named_steps["hdbscan"]

    X_proc = as_dense_float(preprocessor.transform(X_eval_df))
    labels = hdb_model.predict(X_proc)

    valid_mask = labels != -1
    uniq, counts = np.unique(labels[valid_mask], return_counts=True)
    n_found = len(uniq)
    min_share_pct = float(100.0 * counts.min() / counts.sum()) if n_found > 0 else 0.0
    max_share_pct = float(100.0 * counts.max() / counts.sum()) if n_found > 0 else 0.0

    if 2 <= n_found < int(valid_mask.sum()):
        sil = float(
            silhouette_score(
                X_proc[valid_mask],
                labels[valid_mask],
                sample_size=min(silhouette_sample_size, int(valid_mask.sum())),
                random_state=seed,
            )
        )
        db = float(davies_bouldin_score(X_proc[valid_mask], labels[valid_mask]))
        ch = float(calinski_harabasz_score(X_proc[valid_mask], labels[valid_mask]))
    else:
        sil = float("nan")
        db = float("nan")
        ch = float("nan")

    return {
        "n_clusters_found": int(n_found),
        "effective_min_cluster_size": int(hdb_model.effective_min_cluster_size_),
        "effective_min_samples": int(hdb_model.effective_min_samples_),
        "sample_noise_pct": float(hdb_model.sample_noise_pct_),
        "sample_silhouette": float(hdb_model.sample_silhouette_),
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


def tune_hdbscan_with_optuna(
    df_train: pd.DataFrame,
    feature_groups: FeatureGroups,
    *,
    n_trials: int = 50,
    cv_splits: int = 3,
    k_min: int = 2,
    k_max: int = 10,
    max_noise_pct: float = 25.0,
    min_cluster_share: float = 0.03,
    sample_sizes: tuple[int, ...] = (3000, 5000, 8000),
    silhouette_sample_size: int = 3000,
    seed: int = SEED,
) -> tuple[optuna.Study, dict[str, Any], pd.DataFrame, float]:
    """Optimize HDBSCAN hyperparameters with Optuna using unsupervised CV Silhouette."""
    folds = _prepare_cv_folds(df_train, feature_groups, cv_splits=cv_splits, seed=seed)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=min(20, max(10, n_trials // 2)),
    )
    study = optuna.create_study(
        study_name="hdbscan_unsupervised_optuna",
        direction="maximize",
        sampler=sampler,
    )

    def objective(trial: optuna.Trial) -> float:
        min_cluster_size_frac = trial.suggest_float("min_cluster_size_frac", 0.03, 0.14)
        min_samples = trial.suggest_int("min_samples", 15, 100, step=5)
        cluster_selection_method = trial.suggest_categorical(
            "cluster_selection_method", ["eom", "leaf"]
        )
        metric = trial.suggest_categorical("metric", ["euclidean", "manhattan"])
        alpha = trial.suggest_float("alpha", 0.5, 1.5)
        sample_size = trial.suggest_categorical("sample_size", list(sample_sizes))

        fold_sils: list[float] = []
        fold_sample_sils: list[float] = []
        fold_noises: list[float] = []
        fold_ks: list[int] = []
        fold_dbs: list[float] = []
        fold_chs: list[float] = []
        fold_min_shares: list[float] = []
        fold_fit_times: list[float] = []

        for fold_idx, (X_tr, X_va) in enumerate(folds):
            t0 = time.perf_counter()
            model = HDBSCANCentroidModel(
                min_cluster_size_frac=min_cluster_size_frac,
                min_samples=min_samples,
                cluster_selection_method=cluster_selection_method,
                metric=metric,
                alpha=alpha,
                sample_size=sample_size,
                random_state=seed + fold_idx,
            )
            model.fit(X_tr)
            fold_fit_times.append(time.perf_counter() - t0)

            labels = model.predict(X_va)
            valid_mask = labels != -1
            uniq, counts = np.unique(labels[valid_mask], return_counts=True)
            k_found = len(uniq)
            if k_found < 2 or k_found >= int(valid_mask.sum()):
                return -1.0

            min_share = float(counts.min() / counts.sum())
            sil = float(
                silhouette_score(
                    X_va[valid_mask],
                    labels[valid_mask],
                    sample_size=min(silhouette_sample_size, int(valid_mask.sum())),
                    random_state=seed,
                )
            )
            db = float(davies_bouldin_score(X_va[valid_mask], labels[valid_mask]))
            ch = float(calinski_harabasz_score(X_va[valid_mask], labels[valid_mask]))

            fold_sils.append(sil)
            fold_sample_sils.append(float(model.sample_silhouette_))
            fold_noises.append(float(model.sample_noise_pct_))
            fold_ks.append(k_found)
            fold_dbs.append(db)
            fold_chs.append(ch)
            fold_min_shares.append(min_share)

        mean_sil = float(np.mean(fold_sils))
        std_sil = float(np.std(fold_sils))
        max_k_found = max(fold_ks)
        min_k_found = min(fold_ks)
        max_noise_found = float(np.max(fold_noises))
        worst_min_share = float(np.min(fold_min_shares))

        guardrails_ok = (
            (min_k_found >= k_min)
            and (max_k_found <= k_max)
            and (max_noise_found <= max_noise_pct)
            and (worst_min_share >= min_cluster_share)
        )

        k_spread = int(max_k_found - min_k_found)
        stability_score = float(mean_sil - std_sil - 0.02 * k_spread)

        trial.set_user_attr("cv_silhouette_mean", mean_sil)
        trial.set_user_attr("cv_silhouette_std", std_sil)
        trial.set_user_attr("cv_k_spread", k_spread)
        trial.set_user_attr("cv_stability_objective", round(stability_score, 4))
        trial.set_user_attr("cv_sample_silhouette_mean", float(np.nanmean(fold_sample_sils)))
        trial.set_user_attr("cv_n_clusters_mean", round(float(np.mean(fold_ks)), 2))
        trial.set_user_attr("cv_sample_noise_pct", round(float(np.mean(fold_noises)), 2))
        trial.set_user_attr("cv_davies_bouldin_mean", float(np.mean(fold_dbs)))
        trial.set_user_attr("cv_calinski_harabasz_mean", float(np.mean(fold_chs)))
        trial.set_user_attr("cv_min_cluster_pct", round(100.0 * worst_min_share, 2))
        trial.set_user_attr("mean_fold_fit_sec", round(float(np.mean(fold_fit_times)), 4))
        trial.set_user_attr("valid_guardrails", guardrails_ok)

        if not guardrails_ok:
            return stability_score - 1.0
        return stability_score

    t_start = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    tuning_seconds = time.perf_counter() - t_start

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
    return study, dict(study.best_params), trials_df, float(tuning_seconds)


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


def save_tuned_hdbscan_artifact(
    pipeline: Pipeline,
    *,
    feature_names: list[str],
    best_params: dict[str, Any],
    use_adr: bool = USE_ADR,
    model_path: Path = OPTUNA_HDBSCAN_MODEL_PATH,
) -> Path:
    """Persist the fitted tuned HDBSCAN pipeline and metadata for retraining-free inference."""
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


def predict_tuned_hdbscan(
    new_data: pd.DataFrame,
    model_path: Path = OPTUNA_HDBSCAN_MODEL_PATH,
) -> pd.Series:
    """Load the saved Optuna-tuned HDBSCAN pipeline and predict clusters without retraining."""
    saved = joblib.load(model_path)
    pipeline: Pipeline = saved["pipeline"]
    feature_names: list[str] = saved["feature_names"]
    use_adr: bool = saved.get("use_adr", USE_ADR)

    data = new_data
    if any(col not in data.columns for col in feature_names):
        data = engineer_features(data, use_adr=use_adr)

    labels = pipeline.predict(data[feature_names])
    return pd.Series(labels, index=new_data.index, name="Cluster")
