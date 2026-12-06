"""Model 3 (Tuned): CV-only Optuna hyperparameter tuning for CatBoostRegressor.

Strictly uses ``regression_v2_train.csv`` (37,574 unique 25-feature profiles, 0.00% twins).
Held-out ``regression_v2_test.csv`` is NEVER accessed (blocked by ``load_v2_train_xy``).

Protocol:
1. Precompute fold-local ``build_v2_catboost_preprocessor()`` transforms and ``catboost.Pool``
   objects strictly inside each training fold (zero validation leakage; faster CPU training).
2. Run a reproducible Optuna TPE study (3-fold search with MedianPruner for CPU efficiency)
   minimizing CV RMSE.
3. Re-evaluate the winning parameters end-to-end with full unfitted 5-fold Pipelines on BOTH
   ``seed=42`` (matching XGBoost/LightGBM) AND an independent second CV split (``seed=999``).
4. Save only the lightweight JSON tuning report locally (no binary model files committed).
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.regression.dataset_v2 import V2_TRAIN_PATH  # noqa: E402
from hotel_booking.regression.models_v2.catboost_baseline import (  # noqa: E402
    CATBOOST_BASELINE_PARAMS,
    MODEL_NAME,
    build_catboost_baseline_pipeline,
)
from hotel_booking.regression.models_v2.cv_utils import (  # noqa: E402
    DEFAULT_CV_FOLDS,
    DEFAULT_RANDOM_STATE,
    V2_MODEL_RESULTS_DIR,
    load_v2_train_xy,
    run_v2_cv,
    save_cv_summary,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    V2_CATEGORICAL_FEATURES,
    build_v2_catboost_preprocessor,
)

DEFAULT_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "catboost_tuned_cv.json"
DEFAULT_SEARCH_FOLDS = 3
SECOND_CV_SEED = 999


def suggest_catboost_params(
    trial: optuna.Trial,
    *,
    min_iterations: int = 1000,
    max_iterations: int = 2200,
    iteration_step: int = 200,
) -> dict[str, Any]:
    """Define a CPU-efficient Optuna search space for CatBoostRegressor."""
    return {
        **CATBOOST_BASELINE_PARAMS,
        "iterations": trial.suggest_int(
            "iterations", min_iterations, max_iterations, step=iteration_step
        ),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12, log=True),
        "depth": trial.suggest_int("depth", 6, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.2, 3.0, log=True),
        "rsm": trial.suggest_float("rsm", 0.65, 0.95),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "border_count": 128,
    }


def _precompute_catboost_pools(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
    random_state: int,
) -> list[tuple[Pool, Pool, np.ndarray]]:
    """Fit V2 CatBoost preprocessor strictly inside each training fold and build Pools once."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_arr = y.to_numpy(dtype=float)
    cat_cols = list(V2_CATEGORICAL_FEATURES)
    folds: list[tuple[Pool, Pool, np.ndarray]] = []
    for tr_idx, val_idx in kf.split(X):
        prep = build_v2_catboost_preprocessor().fit(X.iloc[tr_idx])
        X_tr = prep.transform(X.iloc[tr_idx])
        X_val = prep.transform(X.iloc[val_idx])
        tr_pool = Pool(X_tr, y_arr[tr_idx], cat_features=cat_cols)
        val_pool = Pool(X_val, cat_features=cat_cols)
        folds.append((tr_pool, val_pool, y_arr[val_idx]))
    return folds


def tune_catboost_cv(
    train_path: Path = V2_TRAIN_PATH,
    *,
    n_trials: int = 10,
    search_splits: int = DEFAULT_SEARCH_FOLDS,
    eval_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    verify_second_seed: bool = True,
    min_iterations: int = 1000,
    max_iterations: int = 2200,
    iteration_step: int = 200,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run CV-only Optuna tuning for CatBoostRegressor strictly on the V2 training split."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y = load_v2_train_xy(train_path)
    folds = _precompute_catboost_pools(X, y, n_splits=search_splits, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_catboost_params(
            trial,
            min_iterations=min_iterations,
            max_iterations=max_iterations,
            iteration_step=iteration_step,
        )
        # Pool already encodes cat_features; pass clean params to CatBoostRegressor.
        fit_params = {k: v for k, v in params.items() if k != "cat_features"}
        fold_rmses: list[float] = []
        for step, (tr_pool, val_pool, y_val) in enumerate(folds):
            model = CatBoostRegressor(**fit_params)
            model.fit(tr_pool)
            preds = model.predict(val_pool)
            fold_rmse = float(root_mean_squared_error(y_val, preds))
            fold_rmses.append(fold_rmse)
            trial.report(float(np.mean(fold_rmses)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_rmses))

    t0 = time.perf_counter()
    study = optuna.create_study(
        study_name="v2_catboost_cv",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1),
    )
    if min_iterations <= 1800 <= max_iterations:
        study.enqueue_trial(
            {
                "iterations": 1800,
                "learning_rate": 0.06,
                "depth": 7,
                "l2_leaf_reg": 3.0,
                "random_strength": 1.0,
                "rsm": 0.80,
                "bagging_temperature": 0.5,
            }
        )

    def _progress_callback(study_obj: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            print(
                f"  Trial {trial.number:2d}/{n_trials} | {search_splits}-fold RMSE="
                f"{trial.value:.4f} | Best={study_obj.best_value:.4f} "
                f"(trial #{study_obj.best_trial.number})",
                flush=True,
            )
        elif trial.state == optuna.trial.TrialState.PRUNED:
            print(f"  Trial {trial.number:2d}/{n_trials} | PRUNED", flush=True)

    study.optimize(objective, n_trials=n_trials, callbacks=[_progress_callback])
    tuning_seconds = round(time.perf_counter() - t0, 2)

    best_params = {
        **CATBOOST_BASELINE_PARAMS,
        "border_count": 128,
        **study.best_trial.params,
    }

    # Re-verify best params with full unfitted 5-fold Pipelines on seed=42 (and seed=999).
    cv_primary = run_v2_cv(
        lambda: build_catboost_baseline_pipeline(best_params),
        X,
        y,
        model_name=f"{MODEL_NAME} (Optuna Tuned)",
        model_params=best_params,
        n_splits=eval_splits,
        random_state=random_state,
    )
    cv_second: dict[str, Any] | None = None
    if verify_second_seed:
        cv_second = run_v2_cv(
            lambda: build_catboost_baseline_pipeline(best_params),
            X,
            y,
            model_name=f"{MODEL_NAME} (Optuna Tuned, seed={SECOND_CV_SEED})",
            model_params=best_params,
            n_splits=eval_splits,
            random_state=SECOND_CV_SEED,
        )

    trial_history = [
        {
            "number": t.number,
            "state": t.state.name,
            "value": float(t.value) if t.value is not None else None,
            "params": dict(t.params),
        }
        for t in study.trials
    ]
    completed_trials = [t for t in trial_history if t["state"] == "COMPLETE"]
    pruned_trials = [t for t in trial_history if t["state"] == "PRUNED"]

    report: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": f"{MODEL_NAME} (Optuna Tuned)",
        "stage": "tuned_cv_only",
        "optuna": {
            "n_trials_requested": n_trials,
            "n_trials_completed": len(completed_trials),
            "n_trials_pruned": len(pruned_trials),
            "search_cv_splits": search_splits,
            "eval_cv_splits": eval_splits,
            "best_trial_number": study.best_trial.number,
            "best_search_cv_rmse": float(study.best_value),
            "tuning_seconds": tuning_seconds,
            "sampler": "TPESampler(seed=42)",
            "pruner": "MedianPruner(n_startup_trials=4, n_warmup_steps=1)",
        },
        "best_params": best_params,
        "cv_primary_seed42": cv_primary,
        "cv_verification_seed999": cv_second,
        "trials": trial_history,
    }
    if output_path is not None:
        save_cv_summary(report, output_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="CV-only Optuna tuning for V2 CatBoostRegressor.")
    parser.add_argument("--n-trials", type=int, default=10, help="Number of Optuna trials.")
    args = parser.parse_args()

    report = tune_catboost_cv(n_trials=args.n_trials)
    m42 = report["cv_primary_seed42"]["metrics"]
    print("\n=== CatBoostRegressor — Optuna Tuned Summary ===", flush=True)
    print(f"  Best params    : {report['best_params']}", flush=True)
    print(
        f"  CV (seed=42)   : Train={m42['train_rmse_mean']:.4f} | "
        f"Val RMSE={m42['val_rmse_mean']:.4f} +/- {m42['val_rmse_std']:.4f} "
        f"(gap {m42['overfit_gap_rmse']:.2f}) | MAE={m42['val_mae_mean']:.4f} | "
        f"R2={m42['val_r2_mean']:.4f}",
        flush=True,
    )
    if report["cv_verification_seed999"] is not None:
        m999 = report["cv_verification_seed999"]["metrics"]
        print(
            f"  CV (seed=999)  : Train={m999['train_rmse_mean']:.4f} | "
            f"Val RMSE={m999['val_rmse_mean']:.4f} +/- {m999['val_rmse_std']:.4f} "
            f"(gap {m999['overfit_gap_rmse']:.2f}) | MAE={m999['val_mae_mean']:.4f} | "
            f"R2={m999['val_r2_mean']:.4f}",
            flush=True,
        )
    print(f"  Tuning time    : {report['optuna']['tuning_seconds']:.1f}s", flush=True)
    print(f"  Saved report   : {DEFAULT_OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
