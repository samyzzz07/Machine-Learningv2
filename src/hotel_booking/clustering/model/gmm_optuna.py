"""Separate Optuna hyperparameter tuning and inference module for GMM clustering.

This module intentionally does not modify any existing GMM, teammate tuning, or shared files.
All hyperparameter selection uses strictly unsupervised criteria (Silhouette score
with a minimum cluster-share safeguard) inside cross-validation on the training split,
while also tracking probabilistic criteria (validation BIC, AIC, and log-likelihood).
"""

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from hotel_booking.clustering.config import GMM_REG_COVAR, SEED, USE_ADR
from hotel_booking.clustering.preprocessing.data_loader import (
    FeatureGroups,
    as_dense_float,
    build_preprocessor,
    engineer_features,
)

OPTUNA_GMM_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "gmm_optuna"
OPTUNA_GMM_MODEL_PATH = OPTUNA_GMM_OUTPUT_DIR / "gmm_optuna_model.pkl"

BASELINE_GMM_PARAMS: dict[str, Any] = {
    "n_components": 4,
    "covariance_type": "full",
    "reg_covar": GMM_REG_COVAR,
    "init_params": "kmeans",
    "n_init": 3,
    "max_iter": 100,
    "tol": 1e-3,
}


def build_tuned_gmm(
    feature_groups: FeatureGroups,
    *,
    n_components: int,
    covariance_type: str = "full",
    reg_covar: float = GMM_REG_COVAR,
    init_params: str = "kmeans",
    n_init: int = 3,
    max_iter: int = 100,
    tol: float = 1e-3,
    random_state: int = SEED,
) -> Pipeline:
    """Build a standalone sklearn Pipeline pairing shared preprocessing with GMM."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_groups)),
            (
                "gmm",
                GaussianMixture(
                    n_components=int(n_components),
                    covariance_type=covariance_type,
                    reg_covar=float(reg_covar),
                    init_params=init_params,
                    n_init=int(n_init),
                    max_iter=int(max_iter),
                    tol=float(tol),
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_gmm_pipeline(
    pipeline: Pipeline,
    X_eval_df: pd.DataFrame,
    *,
    silhouette_sample_size: int = 3000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate a fitted GMM pipeline using strictly unsupervised & probabilistic metrics."""
    preprocessor = pipeline.named_steps["preprocessor"]
    gmm: GaussianMixture = pipeline.named_steps["gmm"]

    X_proc = as_dense_float(preprocessor.transform(X_eval_df))
    labels = gmm.predict(X_proc)
    probs = gmm.predict_proba(X_proc)

    uniq, counts = np.unique(labels, return_counts=True)
    n_found = len(uniq)
    min_share_pct = float(100.0 * counts.min() / counts.sum())
    max_share_pct = float(100.0 * counts.max() / counts.sum())

    val_bic = float(gmm.bic(X_proc))
    val_aic = float(gmm.aic(X_proc))
    val_ll = float(gmm.score(X_proc))
    mean_confidence = float(probs.max(axis=1).mean())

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
        "val_silhouette": sil,
        "val_davies_bouldin": db,
        "val_calinski_harabasz": ch,
        "val_bic": val_bic,
        "val_aic": val_aic,
        "val_log_likelihood": val_ll,
        "mean_max_prob": mean_confidence,
        "min_cluster_pct": min_share_pct,
        "max_cluster_pct": max_share_pct,
        "cluster_sizes": {int(u): int(c) for u, c in zip(uniq, counts)},
        "labels": labels,
        "probabilities": probs,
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


def tune_gmm_with_optuna(
    df_train: pd.DataFrame,
    feature_groups: FeatureGroups,
    *,
    n_trials: int = 50,
    cv_splits: int = 3,
    k_min: int = 2,
    k_max: int = 10,
    min_cluster_share: float = 0.03,
    silhouette_sample_size: int = 3000,
    seed: int = SEED,
) -> tuple[optuna.Study, dict[str, Any], pd.DataFrame, float]:
    """Optimize GMM hyperparameters with Optuna using unsupervised CV Silhouette."""
    folds = _prepare_cv_folds(df_train, feature_groups, cv_splits=cv_splits, seed=seed)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=min(20, max(10, n_trials // 2)),
    )
    study = optuna.create_study(
        study_name="gmm_unsupervised_optuna",
        direction="maximize",
        sampler=sampler,
    )

    def objective(trial: optuna.Trial) -> float:
        n_components = trial.suggest_int("n_components", k_min, k_max)
        covariance_type = trial.suggest_categorical(
            "covariance_type", ["full", "tied", "diag", "spherical"]
        )
        reg_covar = trial.suggest_float("reg_covar", 5e-3, 5e-1, log=True)
        init_params = trial.suggest_categorical("init_params", ["kmeans", "k-means++"])
        n_init = trial.suggest_int("n_init", 3, 10)
        max_iter = trial.suggest_int("max_iter", 100, 400, step=50)
        tol = trial.suggest_float("tol", 1e-4, 1e-2, log=True)

        fold_sils: list[float] = []
        fold_dbs: list[float] = []
        fold_chs: list[float] = []
        fold_bics: list[float] = []
        fold_aics: list[float] = []
        fold_lls: list[float] = []
        fold_min_shares: list[float] = []
        fold_fit_times: list[float] = []

        for fold_idx, (X_tr, X_va) in enumerate(folds):
            t0 = time.perf_counter()
            try:
                gmm = GaussianMixture(
                    n_components=n_components,
                    covariance_type=covariance_type,
                    reg_covar=reg_covar,
                    init_params=init_params,
                    n_init=n_init,
                    max_iter=max_iter,
                    tol=tol,
                    random_state=seed + fold_idx,
                )
                gmm.fit(X_tr)
            except Exception:
                return -1.0
            fold_fit_times.append(time.perf_counter() - t0)

            labels = gmm.predict(X_va)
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
            fold_dbs.append(db)
            fold_chs.append(ch)
            fold_bics.append(float(gmm.bic(X_va)))
            fold_aics.append(float(gmm.aic(X_va)))
            fold_lls.append(float(gmm.score(X_va)))

        mean_sil = float(np.mean(fold_sils))
        std_sil = float(np.std(fold_sils))
        worst_min_share = float(np.min(fold_min_shares))

        trial.set_user_attr("cv_silhouette_mean", mean_sil)
        trial.set_user_attr("cv_silhouette_std", std_sil)
        trial.set_user_attr("cv_davies_bouldin_mean", float(np.mean(fold_dbs)))
        trial.set_user_attr("cv_calinski_harabasz_mean", float(np.mean(fold_chs)))
        trial.set_user_attr("cv_val_bic_mean", float(np.mean(fold_bics)))
        trial.set_user_attr("cv_val_aic_mean", float(np.mean(fold_aics)))
        trial.set_user_attr("cv_val_ll_mean", float(np.mean(fold_lls)))
        trial.set_user_attr("cv_min_cluster_pct", round(100.0 * worst_min_share, 2))
        trial.set_user_attr("mean_fold_fit_sec", round(float(np.mean(fold_fit_times)), 4))
        trial.set_user_attr("balanced", worst_min_share >= min_cluster_share)

        if worst_min_share < min_cluster_share:
            return mean_sil - 1.0
        return mean_sil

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


def save_tuned_gmm_artifact(
    pipeline: Pipeline,
    *,
    feature_names: list[str],
    best_params: dict[str, Any],
    use_adr: bool = USE_ADR,
    model_path: Path = OPTUNA_GMM_MODEL_PATH,
) -> Path:
    """Persist the fitted tuned GMM pipeline and metadata for retraining-free inference."""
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


def predict_tuned_gmm(
    new_data: pd.DataFrame,
    model_path: Path = OPTUNA_GMM_MODEL_PATH,
) -> pd.DataFrame:
    """Load the saved Optuna-tuned GMM pipeline and predict labels & probabilities."""
    saved = joblib.load(model_path)
    pipeline: Pipeline = saved["pipeline"]
    feature_names: list[str] = saved["feature_names"]
    use_adr: bool = saved.get("use_adr", USE_ADR)

    data = new_data
    if any(col not in data.columns for col in feature_names):
        data = engineer_features(data, use_adr=use_adr)

    X_proc = as_dense_float(pipeline.named_steps["preprocessor"].transform(data[feature_names]))
    gmm: GaussianMixture = pipeline.named_steps["gmm"]
    labels = gmm.predict(X_proc)
    probs = gmm.predict_proba(X_proc)

    result = pd.DataFrame({"Cluster": labels}, index=new_data.index)
    for i in range(gmm.n_components):
        result[f"Cluster_{i}_Probability"] = probs[:, i]
    return result
