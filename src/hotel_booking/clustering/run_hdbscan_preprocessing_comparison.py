"""Compare Old (Trial A) vs. New (Continuous-Density FAMD + PCA) preprocessing for HDBSCAN.

Runs both baseline and Optuna-tuned sklearn.cluster.HDBSCAN on the exact same 70/20 split,
computes all distance-based, density-based (DBCV, noise, membership probability), and
artificial-density diagnostics (exact duplicate coordinate %, zero nearest-neighbor %),
saves separate outputs under outputs/hdbscan_continuous/, and appends scores to logs/raghads.csv.

Usage:
    python src/hotel_booking/clustering/run_hdbscan_preprocessing_comparison.py
    python src/hotel_booking/clustering/run_hdbscan_preprocessing_comparison.py --trials 40 --cv 3
okay """

import argparse
from pathlib import Path
import time
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, SEED
from hotel_booking.clustering.model.hdbscan_optuna import (
    HDBSCANCentroidModel,
    build_cluster_profiles,
)
from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    build_preprocessor,
    load_phase1_data,
)
from hotel_booking.clustering.preprocessing.hdbscan_preprocessing import (
    HDBSCAN_ALL_FEATURES,
    build_hdbscan_continuous_preprocessor,
    engineer_hdbscan_continuous_features,
)
from hotel_booking.clustering.score_logger import log_model_score

try:
    from hdbscan.validity import validity_index as compute_dbcv
except Exception:
    compute_dbcv = None

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "hdbscan_continuous"

BASELINE_HDBSCAN_CFG: dict[str, Any] = {
    "min_cluster_size_frac": 0.05,
    "min_samples": 25,
    "cluster_selection_method": "eom",
    "metric": "euclidean",
    "alpha": 1.0,
    "sample_size": 5000,
}


def _density_diagnostics(X_sub: np.ndarray) -> dict[str, float]:
    """Measure artificial discrete density spikes (duplicate coordinates & zero-NN distance)."""
    rounded = np.round(X_sub, 6)
    unique_rows = len(np.unique(rounded, axis=0))
    dup_coord_pct = float(100.0 * (1.0 - unique_rows / len(X_sub)))

    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(X_sub)
    dists, _ = nn.kneighbors(X_sub)
    zero_nn_pct = float(100.0 * np.mean(dists[:, 1] <= 1e-9))
    median_nn_dist = float(np.median(dists[:, 1]))
    return {
        "exact_dup_coord_pct": round(dup_coord_pct, 2),
        "zero_nn_dist_pct": round(zero_nn_pct, 2),
        "median_nn_dist": round(median_nn_dist, 4),
    }


def _fit_and_score(
    *,
    pipeline_label: str,
    variant_label: str,
    prep_builder: Callable[[], Any],
    features: list[str],
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    params: dict[str, Any],
    cv_sil_mean: float | None = None,
    cv_sil_std: float | None = None,
    tuning_sec: float = 0.0,
    seed: int = SEED,
) -> tuple[dict[str, Any], Pipeline, np.ndarray, np.ndarray, np.ndarray]:
    """Fit full preprocessing + HDBSCAN pipeline on df_train and report all scores."""
    t0 = time.perf_counter()
    preprocessor = prep_builder()
    X_train = as_dense_float(preprocessor.fit_transform(df_train[features]))
    X_val = as_dense_float(preprocessor.transform(df_val[features]))

    rng = np.random.default_rng(seed)
    n_sub = min(int(params["sample_size"]), len(X_train))
    sub_idx = np.sort(rng.choice(len(X_train), size=n_sub, replace=False))
    X_sub = X_train[sub_idx]

    mcs = max(20, int(round(n_sub * float(params["min_cluster_size_frac"]))))
    ms = min(max(2, int(params["min_samples"])), mcs)

    raw_hdb = HDBSCAN(
        min_cluster_size=mcs,
        min_samples=ms,
        metric=params["metric"],
        cluster_selection_method=params["cluster_selection_method"],
        alpha=float(params["alpha"]),
        copy=True,
    )
    sub_labels = raw_hdb.fit_predict(X_sub)
    fit_sec = time.perf_counter() - t0

    # Also build sklearn Pipeline wrapper for reusable inference artifact
    full_pipe = Pipeline(
        steps=[
            ("preprocessor", prep_builder()),
            (
                "hdbscan",
                HDBSCANCentroidModel(
                    min_cluster_size_frac=params["min_cluster_size_frac"],
                    min_samples=params["min_samples"],
                    cluster_selection_method=params["cluster_selection_method"],
                    metric=params["metric"],
                    alpha=params["alpha"],
                    sample_size=params["sample_size"],
                    random_state=seed,
                ),
            ),
        ]
    )
    full_pipe.fit(df_train[features])
    val_labels = full_pipe.predict(df_val[features])

    # Diagnostics on training subsample
    diag = _density_diagnostics(X_sub)
    pca_step = preprocessor.named_steps.get("pca") if isinstance(preprocessor, Pipeline) else None
    pca_var_pct = (
        round(100.0 * float(pca_step.explained_variance_ratio_.sum()), 2)
        if pca_step is not None
        else 100.0
    )

    # Sample metrics (non-noise)
    valid_sub = sub_labels != -1
    uniq_sub = np.unique(sub_labels[valid_sub])
    k_sub = len(uniq_sub)
    noise_pct = float(100.0 * np.mean(sub_labels == -1))
    mean_prob = (
        float(np.mean(raw_hdb.probabilities_[valid_sub]))
        if hasattr(raw_hdb, "probabilities_") and valid_sub.any()
        else float("nan")
    )

    if 2 <= k_sub < int(valid_sub.sum()):
        s_sil = float(
            silhouette_score(
                X_sub[valid_sub],
                sub_labels[valid_sub],
                sample_size=min(3000, int(valid_sub.sum())),
                random_state=seed,
            )
        )
        s_db = float(davies_bouldin_score(X_sub[valid_sub], sub_labels[valid_sub]))
        s_ch = float(calinski_harabasz_score(X_sub[valid_sub], sub_labels[valid_sub]))
        dbcv = (
            float(
                compute_dbcv(
                    X_sub.astype(np.float64),
                    sub_labels,
                    metric="cityblock" if params["metric"] == "manhattan" else "euclidean",
                )
            )
            if compute_dbcv is not None
            else float("nan")
        )
    else:
        s_sil = s_db = s_ch = dbcv = float("nan")

    # Validation metrics (held-out 20% split)
    valid_val = val_labels != -1
    uniq_val, counts_val = np.unique(val_labels[valid_val], return_counts=True)
    k_val = len(uniq_val)
    min_pct = float(100.0 * counts_val.min() / counts_val.sum()) if k_val > 0 else 0.0
    max_pct = float(100.0 * counts_val.max() / counts_val.sum()) if k_val > 0 else 0.0

    if 2 <= k_val < int(valid_val.sum()):
        v_sil = float(
            silhouette_score(
                X_val[valid_val],
                val_labels[valid_val],
                sample_size=min(3000, int(valid_val.sum())),
                random_state=seed,
            )
        )
        v_db = float(davies_bouldin_score(X_val[valid_val], val_labels[valid_val]))
        v_ch = float(calinski_harabasz_score(X_val[valid_val], val_labels[valid_val]))
    else:
        v_sil = v_db = v_ch = float("nan")

    # Post-hoc business separation (ADR & cancellation spread across clusters — never trained on!)
    prof = build_cluster_profiles(df_val, val_labels)
    adr_spread = (
        round(float(prof["ADR_mean_posthoc"].max() - prof["ADR_mean_posthoc"].min()), 2)
        if len(prof) >= 2 and "ADR_mean_posthoc" in prof.columns
        else float("nan")
    )
    cancel_spread = (
        round(
            float(
                prof["CancelRate_pct_posthoc"].max() - prof["CancelRate_pct_posthoc"].min()
            ),
            2,
        )
        if len(prof) >= 2 and "CancelRate_pct_posthoc" in prof.columns
        else float("nan")
    )

    record = {
        "pipeline": pipeline_label,
        "variant": variant_label,
        "dims": int(X_sub.shape[1]),
        "pca_var_pct": pca_var_pct,
        "exact_dup_coord_pct": diag["exact_dup_coord_pct"],
        "zero_nn_dist_pct": diag["zero_nn_dist_pct"],
        "median_nn_dist": diag["median_nn_dist"],
        "n_clusters": int(k_val),
        "min_cluster_size": int(mcs),
        "min_samples": int(ms),
        "method": params["cluster_selection_method"],
        "metric": params["metric"],
        "alpha": round(float(params["alpha"]), 4),
        "sample_size": int(params["sample_size"]),
        "sample_noise_pct": round(noise_pct, 2),
        "mean_membership_prob": round(mean_prob, 4) if np.isfinite(mean_prob) else np.nan,
        "dbcv": round(dbcv, 4) if np.isfinite(dbcv) else np.nan,
        "cv_silhouette_mean": None if cv_sil_mean is None else round(cv_sil_mean, 4),
        "cv_silhouette_std": None if cv_sil_std is None else round(cv_sil_std, 4),
        "sample_silhouette": round(s_sil, 4) if np.isfinite(s_sil) else np.nan,
        "sample_davies_bouldin": round(s_db, 4) if np.isfinite(s_db) else np.nan,
        "sample_calinski_harabasz": round(s_ch, 2) if np.isfinite(s_ch) else np.nan,
        "val_silhouette": round(v_sil, 4) if np.isfinite(v_sil) else np.nan,
        "val_davies_bouldin": round(v_db, 4) if np.isfinite(v_db) else np.nan,
        "val_calinski_harabasz": round(v_ch, 2) if np.isfinite(v_ch) else np.nan,
        "min_cluster_pct": round(min_pct, 2),
        "max_cluster_pct": round(max_pct, 2),
        "adr_spread_posthoc": adr_spread,
        "cancel_spread_pct_posthoc": cancel_spread,
        "fit_time_sec": round(fit_sec, 4),
        "tuning_time_sec": round(tuning_sec, 2),
    }
    return record, full_pipe, X_val, val_labels, prof


def _tune_pipeline_with_optuna(
    *,
    prep_builder: Callable[[], Any],
    features: list[str],
    df_train: pd.DataFrame,
    n_trials: int = 40,
    cv_splits: int = 3,
    k_min: int = 2,
    k_max: int = 10,
    max_noise_pct: float = 30.0,
    min_cluster_share: float = 0.03,
    seed: int = SEED,
) -> tuple[dict[str, Any], float, float, float, pd.DataFrame]:
    """Run strictly unsupervised 3-fold CV Optuna tuning on a given preprocessing pipeline."""
    X_df = df_train[features].reset_index(drop=True)
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in kf.split(X_df):
        prep = prep_builder()
        X_tr = as_dense_float(prep.fit_transform(X_df.iloc[tr_idx]))
        X_va = as_dense_float(prep.transform(X_df.iloc[va_idx]))
        folds.append((X_tr, X_va))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=min(18, max(10, n_trials // 2)),
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        mcs_frac = trial.suggest_float("min_cluster_size_frac", 0.025, 0.14)
        min_samples = trial.suggest_int("min_samples", 10, 80, step=5)
        method = trial.suggest_categorical("cluster_selection_method", ["eom", "leaf"])
        metric = trial.suggest_categorical("metric", ["euclidean", "manhattan"])
        alpha = trial.suggest_float("alpha", 0.6, 1.4)
        sample_size = trial.suggest_categorical("sample_size", [3000, 5000, 8000])

        fold_sils, fold_ks, fold_noises, fold_min_shares = [], [], [], []
        for f_idx, (X_tr, X_va) in enumerate(folds):
            model = HDBSCANCentroidModel(
                min_cluster_size_frac=mcs_frac,
                min_samples=min_samples,
                cluster_selection_method=method,
                metric=metric,
                alpha=alpha,
                sample_size=sample_size,
                random_state=seed + f_idx,
            )
            model.fit(X_tr)
            lbl = model.predict(X_va)
            valid = lbl != -1
            uniq, cnts = np.unique(lbl[valid], return_counts=True)
            k_found = len(uniq)
            if k_found < 2 or k_found >= int(valid.sum()):
                return -1.0
            sil = float(
                silhouette_score(
                    X_va[valid],
                    lbl[valid],
                    sample_size=min(3000, int(valid.sum())),
                    random_state=seed,
                )
            )
            fold_sils.append(sil)
            fold_ks.append(k_found)
            fold_noises.append(float(model.sample_noise_pct_))
            fold_min_shares.append(float(cnts.min() / cnts.sum()))

        mean_sil = float(np.mean(fold_sils))
        std_sil = float(np.std(fold_sils))
        k_spread = int(max(fold_ks) - min(fold_ks))
        guardrails_ok = (
            min(fold_ks) >= k_min
            and max(fold_ks) <= k_max
            and max(fold_noises) <= max_noise_pct
            and min(fold_min_shares) >= min_cluster_share
        )
        score = mean_sil - std_sil - 0.02 * k_spread

        trial.set_user_attr("cv_silhouette_mean", mean_sil)
        trial.set_user_attr("cv_silhouette_std", std_sil)
        trial.set_user_attr("cv_n_clusters_mean", round(float(np.mean(fold_ks)), 2))
        trial.set_user_attr("cv_noise_pct", round(float(np.mean(fold_noises)), 2))
        trial.set_user_attr("guardrails_ok", guardrails_ok)
        return score if guardrails_ok else score - 1.0

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    tuning_sec = time.perf_counter() - t0

    best = study.best_trial
    trials_df = pd.DataFrame(
        [
            {"trial": t.number, "value": t.value, **t.params, **t.user_attrs}
            for t in study.trials
        ]
    )
    return (
        dict(study.best_params),
        float(best.user_attrs.get("cv_silhouette_mean", np.nan)),
        float(best.user_attrs.get("cv_silhouette_std", np.nan)),
        float(tuning_sec),
        trials_df,
    )


def _plot_side_by_side(
    X_old: np.ndarray,
    lbl_old: np.ndarray,
    X_new: np.ndarray,
    lbl_new: np.ndarray,
    old_title: str,
    new_title: str,
    out_path: Path,
) -> None:
    """Plot Old vs. New HDBSCAN validation clusters side-by-side in 2D PCA."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, X_mat, lbl, title in [
        (axes[0], X_old, lbl_old, old_title),
        (axes[1], X_new, lbl_new, new_title),
    ]:
        pts = PCA(n_components=2, random_state=SEED).fit_transform(X_mat)
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=lbl, cmap="tab10", s=8, alpha=0.55)
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.2)
        fig.colorbar(sc, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, (df_train, df_val, _), fg = load_phase1_data(args.data)
    df_train_new = engineer_hdbscan_continuous_features(df_train)
    df_val_new = engineer_hdbscan_continuous_features(df_val)

    old_builder = lambda: build_preprocessor(fg)  # noqa: E731
    new_builder = lambda: build_hdbscan_continuous_preprocessor(  # noqa: E731
        n_pca_components=3, cat_weight=0.5, min_cat_frequency=0.05, seed=SEED
    )

    print("1/4 Evaluating Old Pipeline (Trial A) — Baseline HDBSCAN...")
    rec_old_base, _, _, _, _ = _fit_and_score(
        pipeline_label="Old (Trial A 4D)",
        variant_label="Baseline",
        prep_builder=old_builder,
        features=fg.all_features,
        df_train=df_train,
        df_val=df_val,
        params=BASELINE_HDBSCAN_CFG,
    )

    print(f"2/4 Tuning Old Pipeline (Trial A) — Optuna ({args.trials} trials, {args.cv}-fold CV)...")
    old_best_p, old_cv_m, old_cv_s, old_t_sec, old_trials = _tune_pipeline_with_optuna(
        prep_builder=old_builder,
        features=fg.all_features,
        df_train=df_train,
        n_trials=args.trials,
        cv_splits=args.cv,
    )
    rec_old_tuned, _, X_val_old, lbl_old, prof_old = _fit_and_score(
        pipeline_label="Old (Trial A 4D)",
        variant_label="Optuna-Tuned",
        prep_builder=old_builder,
        features=fg.all_features,
        df_train=df_train,
        df_val=df_val,
        params=old_best_p,
        cv_sil_mean=old_cv_m,
        cv_sil_std=old_cv_s,
        tuning_sec=old_t_sec,
    )

    print("3/4 Evaluating New Pipeline (Continuous FAMD + PCA3) — Baseline HDBSCAN...")
    rec_new_base, _, _, _, _ = _fit_and_score(
        pipeline_label="New (Continuous FAMD+PCA3)",
        variant_label="Baseline",
        prep_builder=new_builder,
        features=HDBSCAN_ALL_FEATURES,
        df_train=df_train_new,
        df_val=df_val_new,
        params=BASELINE_HDBSCAN_CFG,
    )

    print(f"4/4 Tuning New Pipeline (Continuous FAMD + PCA3) — Optuna ({args.trials} trials, {args.cv}-fold CV)...")
    new_best_p, new_cv_m, new_cv_s, new_t_sec, new_trials = _tune_pipeline_with_optuna(
        prep_builder=new_builder,
        features=HDBSCAN_ALL_FEATURES,
        df_train=df_train_new,
        n_trials=args.trials,
        cv_splits=args.cv,
    )
    rec_new_tuned, new_pipe, X_val_new, lbl_new, prof_new = _fit_and_score(
        pipeline_label="New (Continuous FAMD+PCA3)",
        variant_label="Optuna-Tuned",
        prep_builder=new_builder,
        features=HDBSCAN_ALL_FEATURES,
        df_train=df_train_new,
        df_val=df_val_new,
        params=new_best_p,
        cv_sil_mean=new_cv_m,
        cv_sil_std=new_cv_s,
        tuning_sec=new_t_sec,
    )

    # Persist new pipeline model & verify retraining-free reload
    model_path = out_dir / "hdbscan_continuous_optuna_model.pkl"
    joblib.dump(
        {"pipeline": new_pipe, "feature_names": HDBSCAN_ALL_FEATURES, "best_params": new_best_p},
        model_path,
    )
    reloaded = joblib.load(model_path)["pipeline"].predict(df_val_new[HDBSCAN_ALL_FEATURES])
    assert np.array_equal(reloaded, lbl_new), "Reloaded continuous HDBSCAN predictions mismatch!"

    comparison = pd.DataFrame([rec_old_base, rec_old_tuned, rec_new_base, rec_new_tuned])
    comparison.to_csv(out_dir / "old_vs_new_hdbscan_comparison.csv", index=False)
    old_trials.to_csv(out_dir / "old_pipeline_optuna_trials.csv", index=False)
    new_trials.to_csv(out_dir / "new_pipeline_optuna_trials.csv", index=False)
    prof_old.to_csv(out_dir / "old_tuned_cluster_profiles.csv", index=False)
    prof_new.to_csv(out_dir / "new_tuned_cluster_profiles.csv", index=False)

    _plot_side_by_side(
        X_val_old,
        lbl_old,
        X_val_new,
        lbl_new,
        f"Old Trial A (k={rec_old_tuned['n_clusters']}, dup={rec_old_tuned['exact_dup_coord_pct']}%)",
        f"New Continuous FAMD+PCA3 (k={rec_new_tuned['n_clusters']}, dup={rec_new_tuned['exact_dup_coord_pct']}%)",
        out_dir / "old_vs_new_hdbscan_pca.png",
    )

    # Append New Pipeline scores (scores only, zero raw data) to logs/raghads.csv
    for rec in (rec_new_base, rec_new_tuned):
        log_model_score(
            model="HDBSCAN (Continuous FAMD+PCA3)",
            variant=rec["variant"],
            n_clusters=rec["n_clusters"],
            cv_silhouette=rec["cv_silhouette_mean"],
            val_silhouette=rec["val_silhouette"],
            val_davies_bouldin=rec["val_davies_bouldin"],
            val_calinski_harabasz=rec["val_calinski_harabasz"],
            min_cluster_pct=rec["min_cluster_pct"],
            fit_time_sec=rec["fit_time_sec"],
            tuning_time_sec=rec["tuning_time_sec"],
            extra_metrics={
                "dbcv": rec["dbcv"],
                "sample_silhouette": rec["sample_silhouette"],
                "sample_noise_pct": rec["sample_noise_pct"],
                "mean_membership_prob": rec["mean_membership_prob"],
                "exact_dup_coord_pct": rec["exact_dup_coord_pct"],
                "zero_nn_dist_pct": rec["zero_nn_dist_pct"],
                "pca_var_pct": rec["pca_var_pct"],
            },
            hyperparameters={
                "min_cluster_size": rec["min_cluster_size"],
                "min_samples": rec["min_samples"],
                "method": rec["method"],
                "metric": rec["metric"],
                "alpha": rec["alpha"],
                "sample_size": rec["sample_size"],
            },
            source_script="run_hdbscan_preprocessing_comparison.py",
        )

    print("\n=== OLD vs. NEW HDBSCAN PREPROCESSING — ALL SCORES ===")
    print(comparison.to_string(index=False))
    print("\n=== NEW PIPELINE TUNED CLUSTER PROFILES (Validation; ADR & Cancel post-hoc) ===")
    print(prof_new.to_string(index=False))
    print("\n=== OLD PIPELINE TUNED CLUSTER PROFILES (Validation; ADR & Cancel post-hoc) ===")
    print(prof_old.to_string(index=False))
    print("\nSaved comparison artifacts to:", out_dir.resolve())
    print("Appended New Pipeline scores to logs/raghads.csv (append-only, no raw data).")


if __name__ == "__main__":
    main()
