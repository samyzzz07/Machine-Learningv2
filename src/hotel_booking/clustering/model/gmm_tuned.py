"""Optuna hyperparameter tuning for Gaussian Mixture Models (strictly unsupervised).

All tuning outputs and model artifacts are written to a dedicated directory
(`clustering/outputs/gmm_tuned/`) so the original GMM module and artifacts remain untouched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from hotel_booking.clustering.config import (
    CAT_MODE,
    K_CANDIDATES,
    N_CLUSTERS,
    SEED,
    USE_ADR,
    USE_LOG,
)
from hotel_booking.clustering.preprocessing.data_loader import engineer_features
from hotel_booking.clustering.preprocessing.pca_clusters import (
    fit_pca_spaces,
    transform_future,
)

TUNED_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "gmm_tuned"
TUNED_MODEL_PATH = TUNED_OUTPUT_DIR / "best_tuned_gmm_model.pkl"

COVARIANCE_TYPES = ("full", "tied", "diag", "spherical")
INIT_PARAMS_CHOICES = ("kmeans", "k-means++")
N_INIT_CHOICES = (3, 5, 10)
DEFAULT_K_MIN = min(K_CANDIDATES)
DEFAULT_K_MAX = max(K_CANDIDATES)


def _to_dense_float(X: Any) -> np.ndarray:
    if hasattr(X, "toarray"):
        X = X.toarray()
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("X must be a finite 2D numeric matrix.")
    return arr


def _evaluate_gmm_partition(
    model: GaussianMixture,
    X_model_space: np.ndarray,
    X_common_space: np.ndarray,
    *,
    X_train_model_space: np.ndarray,
    random_state: int = SEED,
) -> dict[str, Any]:
    """Compute strictly unsupervised clustering metrics on a dataset split."""
    labels = model.predict(X_model_space)
    unique, counts = np.unique(labels, return_counts=True)
    n_active = int(len(unique))
    n_samples = int(len(labels))
    min_share = float(counts.min() / n_samples) if n_samples else 0.0
    max_share = float(counts.max() / n_samples) if n_samples else 0.0

    if 2 <= n_active < n_samples:
        sil = float(
            silhouette_score(
                X_common_space,
                labels,
                sample_size=min(3000, n_samples),
                random_state=random_state,
            )
        )
        db = float(davies_bouldin_score(X_common_space, labels))
        ch = float(calinski_harabasz_score(X_common_space, labels))
    else:
        sil = float("nan")
        db = float("nan")
        ch = float("nan")

    return {
        "n_active_clusters": n_active,
        "min_cluster_size": int(counts.min()) if len(counts) else 0,
        "max_cluster_size": int(counts.max()) if len(counts) else 0,
        "min_cluster_pct": round(100.0 * min_share, 2),
        "max_cluster_pct": round(100.0 * max_share, 2),
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
        "avg_log_likelihood": float(model.score(X_model_space)),
        "train_aic": float(model.aic(X_train_model_space)),
        "train_bic": float(model.bic(X_train_model_space)),
    }


def _fit_gmm_from_params(
    X_train: np.ndarray,
    params: dict[str, Any],
    *,
    random_state: int = SEED,
) -> tuple[GaussianMixture, float]:
    start = time.perf_counter()
    model = GaussianMixture(
        n_components=int(params["n_components"]),
        covariance_type=str(params["covariance_type"]),
        reg_covar=float(params["reg_covar"]),
        init_params=str(params["init_params"]),
        n_init=int(params["n_init"]),
        tol=float(params["tol"]),
        max_iter=300,
        random_state=random_state,
    )
    model.fit(X_train)
    elapsed = time.perf_counter() - start
    return model, elapsed


def tune_gmm_optuna(
    X_train: Any,
    X_val: Any,
    *,
    X_predict: Any = None,
    X_full: Any = None,
    feature_names: list[str] | None = None,
    preprocessor: Any = None,
    use_adr: bool = USE_ADR,
    adr_cap: float | None = None,
    n_trials: int = 40,
    k_min: int = DEFAULT_K_MIN,
    k_max: int = DEFAULT_K_MAX,
    min_cluster_pct: float = 0.02,
    use_pca_search: bool = True,
    random_state: int = SEED,
    output_dir: Path | str = TUNED_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run Optuna TPE hyperparameter optimization for GMM using unsupervised criteria.

    Models are fit on `X_train` and selected strictly by unsupervised validation
    Silhouette score (evaluated in the shared raw preprocessed space) subject to a
    minimum cluster-size guardrail so degenerate/singleton splits are rejected.
    `X_predict` (holdout split) is never seen during tuning and is only used once
    at the end to compare baseline vs. tuned performance.
    """
    if k_min < 2 or k_max < k_min:
        raise ValueError(f"Invalid k bounds: k_min={k_min}, k_max={k_max}")
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")

    out_dir = Path(output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_tr = _to_dense_float(X_train)
    X_va = _to_dense_float(X_val)
    X_pr = None if X_predict is None else _to_dense_float(X_predict)
    X_all = X_tr if X_full is None else _to_dense_float(X_full)

    if use_pca_search and X_tr.shape[1] >= 2:
        train_spaces, pca_models, _ = fit_pca_spaces(X_tr)
        val_spaces = transform_future(X_va, pca_models)
        pred_spaces = None if X_pr is None else transform_future(X_pr, pca_models)
        all_spaces = transform_future(X_all, pca_models)
        space_choices = tuple(train_spaces.keys())
    else:
        pca_models = {}
        train_spaces = {"raw": X_tr}
        val_spaces = {"raw": X_va}
        pred_spaces = None if X_pr is None else {"raw": X_pr}
        all_spaces = {"raw": X_all}
        space_choices = ("raw",)

    # 1. Baseline GMM on raw preprocessed features
    baseline_params = {
        "feature_space": "raw",
        "n_components": min(N_CLUSTERS, max(2, len(X_tr) - 1)),
        "covariance_type": "full",
        "reg_covar": 1e-6,
        "init_params": "kmeans",
        "n_init": 3,
        "tol": 1e-3,
    }
    baseline_model, baseline_time = _fit_gmm_from_params(
        X_tr, baseline_params, random_state=random_state
    )
    baseline_val_metrics = _evaluate_gmm_partition(
        baseline_model,
        X_va,
        X_va,
        X_train_model_space=X_tr,
        random_state=random_state,
    )
    baseline_pred_metrics = (
        None
        if X_pr is None
        else _evaluate_gmm_partition(
            baseline_model,
            X_pr,
            X_pr,
            X_train_model_space=X_tr,
            random_state=random_state,
        )
    )

    # 2. Optuna study (strictly unsupervised objective on validation split)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(
        direction="maximize", sampler=sampler, study_name="gmm_unsupervised"
    )

    trial_records: list[dict[str, Any]] = []
    tuning_start = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        feature_space = trial.suggest_categorical("feature_space", list(space_choices))
        n_components = trial.suggest_int("n_components", k_min, k_max)
        covariance_type = trial.suggest_categorical("covariance_type", list(COVARIANCE_TYPES))
        reg_covar = trial.suggest_float("reg_covar", 1e-6, 1e-1, log=True)
        init_params = trial.suggest_categorical("init_params", list(INIT_PARAMS_CHOICES))
        n_init = trial.suggest_categorical("n_init", list(N_INIT_CHOICES))
        tol = trial.suggest_float("tol", 1e-4, 1e-2, log=True)

        params = {
            "feature_space": feature_space,
            "n_components": n_components,
            "covariance_type": covariance_type,
            "reg_covar": reg_covar,
            "init_params": init_params,
            "n_init": n_init,
            "tol": tol,
        }

        Z_tr = train_spaces[feature_space]
        Z_va = val_spaces[feature_space]

        try:
            model, fit_time = _fit_gmm_from_params(Z_tr, params, random_state=random_state)
            metrics = _evaluate_gmm_partition(
                model,
                Z_va,
                X_va,
                X_train_model_space=Z_tr,
                random_state=random_state,
            )
            converged = bool(model.converged_)
        except Exception as exc:
            trial_records.append(
                {
                    "trial": trial.number,
                    **params,
                    "objective": -3.0,
                    "valid_clusters": False,
                    "converged": False,
                    "fit_time_sec": float("nan"),
                    "error": str(exc),
                }
            )
            return -3.0

        min_share = metrics["min_cluster_pct"] / 100.0
        has_valid_silhouette = np.isfinite(metrics["silhouette"])
        valid_clusters = (
            has_valid_silhouette
            and metrics["n_active_clusters"] == n_components
            and min_share >= min_cluster_pct
        )

        # Valid partitions always rank above penalized degenerate partitions
        score = metrics["silhouette"] if valid_clusters else (-2.0 + min_share)

        for key, value in metrics.items():
            trial.set_user_attr(key, value)
        trial.set_user_attr("valid_clusters", valid_clusters)
        trial.set_user_attr("converged", converged)
        trial.set_user_attr("fit_time_sec", round(fit_time, 4))

        trial_records.append(
            {
                "trial": trial.number,
                **params,
                "objective": float(score),
                "valid_clusters": valid_clusters,
                "converged": converged,
                "fit_time_sec": round(fit_time, 4),
                **metrics,
                "error": "",
            }
        )
        return float(score)

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    total_tuning_time = time.perf_counter() - tuning_start

    trials_df = pd.DataFrame(trial_records)
    valid_trials = trials_df[trials_df["valid_clusters"]] if not trials_df.empty else trials_df
    if valid_trials.empty:
        # Fallback if strict min_cluster_pct eliminated all trials (e.g. tiny synthetic sets)
        feasible = trials_df.dropna(subset=["silhouette"])
        if feasible.empty:
            raise ValueError("Optuna found no valid GMM configuration.")
        best_row = feasible.loc[feasible["silhouette"].idxmax()]
    else:
        best_row = valid_trials.loc[valid_trials["objective"].idxmax()]

    best_params = {
        "feature_space": str(best_row["feature_space"]),
        "n_components": int(best_row["n_components"]),
        "covariance_type": str(best_row["covariance_type"]),
        "reg_covar": float(best_row["reg_covar"]),
        "init_params": str(best_row["init_params"]),
        "n_init": int(best_row["n_init"]),
        "tol": float(best_row["tol"]),
    }

    # 3. Refit final tuned model on the winning feature space of X_train
    best_space = best_params["feature_space"]
    best_pca_model = pca_models.get(best_space)
    Z_tr_best = train_spaces[best_space]
    Z_va_best = val_spaces[best_space]
    Z_all_best = all_spaces[best_space]

    tuned_model, tuned_fit_time = _fit_gmm_from_params(
        Z_tr_best, best_params, random_state=random_state
    )
    tuned_val_metrics = _evaluate_gmm_partition(
        tuned_model,
        Z_va_best,
        X_va,
        X_train_model_space=Z_tr_best,
        random_state=random_state,
    )
    tuned_pred_metrics = (
        None
        if pred_spaces is None
        else _evaluate_gmm_partition(
            tuned_model,
            pred_spaces[best_space],
            X_pr,
            X_train_model_space=Z_tr_best,
            random_state=random_state,
        )
    )

    # 4. Build Baseline vs. Tuned comparison table
    comparison_rows = [
        {
            "model": "baseline_gmm",
            "split": "validation_20pct",
            **baseline_params,
            "fit_time_sec": round(baseline_time, 4),
            **baseline_val_metrics,
        },
        {
            "model": "tuned_gmm_optuna",
            "split": "validation_20pct",
            **best_params,
            "fit_time_sec": round(tuned_fit_time, 4),
            **tuned_val_metrics,
        },
    ]
    if baseline_pred_metrics is not None and tuned_pred_metrics is not None:
        comparison_rows.extend(
            [
                {
                    "model": "baseline_gmm",
                    "split": "holdout_predict_10pct",
                    **baseline_params,
                    "fit_time_sec": round(baseline_time, 4),
                    **baseline_pred_metrics,
                },
                {
                    "model": "tuned_gmm_optuna",
                    "split": "holdout_predict_10pct",
                    **best_params,
                    "fit_time_sec": round(tuned_fit_time, 4),
                    **tuned_pred_metrics,
                },
            ]
        )
    comparison_df = pd.DataFrame(comparison_rows)

    # 5. Persist artifacts (all in dedicated gmm_tuned directory)
    trials_df.to_csv(out_dir / "gmm_optuna_trials.csv", index=False)
    comparison_df.to_csv(out_dir / "gmm_baseline_vs_tuned.csv", index=False)

    model_artifact = {
        "preprocessor": preprocessor,
        "pca_model": best_pca_model,
        "feature_space": best_space,
        "model": tuned_model,
        "feature_names": feature_names,
        "use_adr": use_adr,
        "adr_cap": adr_cap,
        "best_params": best_params,
        "n_components": best_params["n_components"],
        "covariance_type": best_params["covariance_type"],
        "random_state": random_state,
    }
    joblib.dump(model_artifact, out_dir / "best_tuned_gmm_model.pkl")

    all_labels = tuned_model.predict(Z_all_best)
    all_probs = tuned_model.predict_proba(Z_all_best)
    clustered_df = pd.DataFrame({"Cluster": all_labels})
    for idx in range(best_params["n_components"]):
        clustered_df[f"Cluster_{idx}_Probability"] = all_probs[:, idx]
    clustered_df.to_csv(out_dir / "gmm_tuned_clustered.csv", index=False)

    summary = {
        "optimizer": "optuna_tpe",
        "seed": random_state,
        "n_trials": n_trials,
        "total_tuning_time_sec": round(total_tuning_time, 2),
        "objective": "validation_silhouette_in_raw_preprocessed_space",
        "min_cluster_pct_guardrail": round(100.0 * min_cluster_pct, 2),
        "feature_names": feature_names,
        "preprocessing_config": {
            "use_adr": use_adr,
            "use_log": USE_LOG,
            "cat_mode": CAT_MODE,
        },
        "search_space": {
            "feature_space": list(space_choices),
            "n_components": [k_min, k_max],
            "covariance_type": list(COVARIANCE_TYPES),
            "reg_covar": [1e-6, 1e-1],
            "init_params": list(INIT_PARAMS_CHOICES),
            "n_init": list(N_INIT_CHOICES),
            "tol": [1e-4, 1e-2],
        },
        "baseline_params": baseline_params,
        "best_params": best_params,
        "baseline_validation_metrics": baseline_val_metrics,
        "tuned_validation_metrics": tuned_val_metrics,
        "baseline_holdout_metrics": baseline_pred_metrics,
        "tuned_holdout_metrics": tuned_pred_metrics,
    }
    (out_dir / "gmm_tuning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # 6. Generate figures in outputs/gmm_tuned/figures/
    plot_tuning_results(trials_df, X_all, all_labels, fig_dir)

    return {
        "study": study,
        "model_artifact": model_artifact,
        "trials_df": trials_df,
        "comparison_df": comparison_df,
        "clustered_df": clustered_df,
        "summary": summary,
    }


def predict_tuned_gmm(
    new_data: pd.DataFrame | np.ndarray,
    model_path: Path | str = TUNED_MODEL_PATH,
) -> pd.DataFrame:
    """Predict cluster labels and probabilities using the saved tuned GMM artifact."""
    saved = joblib.load(model_path)
    preprocessor = saved.get("preprocessor")
    pca_model = saved.get("pca_model")
    model: GaussianMixture = saved["model"]
    feature_names = saved.get("feature_names")
    use_adr = saved.get("use_adr", USE_ADR)
    adr_cap = saved.get("adr_cap")

    if preprocessor is not None:
        if not isinstance(new_data, pd.DataFrame):
            raise TypeError("new_data must be a pandas DataFrame when a preprocessor is saved.")

        data = new_data
        if feature_names is not None and any(col not in data.columns for col in feature_names):
            data = engineer_features(data, use_adr=use_adr, adr_cap=adr_cap)
        elif use_adr and adr_cap is not None and "ADR" in data.columns:
            data = data.copy()
            data["ADR_clipped"] = data["ADR"].clip(lower=0, upper=adr_cap)

        if feature_names is not None:
            data = data[feature_names]

        X_proc = _to_dense_float(preprocessor.transform(data))
    else:
        data = new_data
        if isinstance(data, pd.DataFrame) and feature_names is not None:
            if all(col in data.columns for col in feature_names):
                data = data[feature_names]
        X_proc = _to_dense_float(data)

    if pca_model is not None:
        X_proc = _to_dense_float(pca_model.transform(X_proc))

    labels = model.predict(X_proc)
    probabilities = model.predict_proba(X_proc)

    result = pd.DataFrame({"Cluster": labels})
    for idx in range(model.n_components):
        result[f"Cluster_{idx}_Probability"] = probabilities[:, idx]
    return result


def plot_tuning_results(
    trials_df: pd.DataFrame,
    X_raw_preprocessed: np.ndarray,
    labels: np.ndarray,
    fig_dir: Path,
) -> None:
    """Save Optuna history, parameter comparison, 2D PCA clusters, and cluster sizes."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Optimization history (valid trials only for clean visual scale)
    valid = trials_df[trials_df["valid_clusters"]].copy()
    plt.figure(figsize=(9, 5))
    if not valid.empty:
        running_best = valid["silhouette"].cummax()
        plt.scatter(valid["trial"], valid["silhouette"], alpha=0.75, label="Valid Trial Silhouette")
        plt.plot(valid["trial"], running_best, color="crimson", linewidth=2, label="Best So Far")
    else:
        plt.plot(trials_df["trial"], trials_df["objective"], marker="o", label="Objective")
    plt.xlabel("Optuna Trial")
    plt.ylabel("Validation Silhouette Score")
    plt.title("Optuna GMM Tuning History")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(fig_dir / "optuna_optimization_history.png", bbox_inches="tight")
    plt.close()

    # 2. Silhouette by n_components and covariance_type
    if not valid.empty:
        plt.figure(figsize=(9, 5))
        for cov in valid["covariance_type"].unique():
            sub = valid[valid["covariance_type"] == cov]
            best_by_k = sub.groupby("n_components")["silhouette"].max().sort_index()
            plt.plot(best_by_k.index, best_by_k.values, marker="o", label=cov)
        plt.xlabel("Number of Components (k)")
        plt.ylabel("Best Validation Silhouette")
        plt.title("Optuna GMM: Best Validation Silhouette by k and Covariance")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(fig_dir / "optuna_param_silhouette.png", bbox_inches="tight")
        plt.close()

    # 3. 2D PCA cluster scatter
    if X_raw_preprocessed.shape[1] >= 2:
        X_2d = PCA(n_components=2, random_state=SEED).fit_transform(X_raw_preprocessed)
        plt.figure(figsize=(9, 6))
        scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="tab10", alpha=0.45, s=12)
        plt.xlabel("PCA Component 1")
        plt.ylabel("PCA Component 2")
        plt.title("Tuned GMM Clusters (2D PCA Projection)")
        plt.colorbar(scatter, label="Cluster")
        plt.savefig(fig_dir / "gmm_tuned_clusters_pca.png", bbox_inches="tight")
        plt.close()

    # 4. Cluster size distribution
    unique, counts = np.unique(labels, return_counts=True)
    plt.figure(figsize=(8, 5))
    plt.bar(unique, counts)
    plt.xlabel("Cluster")
    plt.ylabel("Number of Bookings")
    plt.title("Tuned GMM Cluster Size Distribution")
    plt.savefig(fig_dir / "gmm_tuned_cluster_sizes.png", bbox_inches="tight")
    plt.close()
