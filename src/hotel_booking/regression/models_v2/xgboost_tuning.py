"""Model 1 (Tuned): CV-only Optuna hyperparameter tuning for XGBRegressor (Native Cat).

Strictly uses ``regression_v2_train.csv`` (37,574 unique 25-feature profiles, 0.00% twins).
Held-out ``regression_v2_test.csv`` is NEVER accessed (blocked by ``load_v2_train_xy``).

Protocol:
1. Precompute the 5 fold-local ``build_v2_native_categorical_preprocessor()`` transforms
   strictly inside each training fold (zero validation leakage; exact parity with Pipeline).
2. Run a reproducible Optuna TPE study with MedianPruner minimizing 5-fold CV RMSE.
3. Re-evaluate the best parameters with full unfitted Pipelines on BOTH ``seed=42`` AND an
   independent second CV split (``seed=999``) to confirm zero CV-selection overfitting.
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
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.regression.dataset_v2 import V2_TRAIN_PATH  # noqa: E402
from hotel_booking.regression.models_v2.cv_utils import (  # noqa: E402
    DEFAULT_CV_FOLDS,
    DEFAULT_RANDOM_STATE,
    V2_MODEL_RESULTS_DIR,
    load_v2_train_xy,
    run_v2_cv,
    save_cv_summary,
)
from hotel_booking.regression.models_v2.xgboost_baseline import (  # noqa: E402
    MODEL_NAME,
    XGBOOST_BASELINE_PARAMS,
    build_xgboost_baseline_pipeline,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    build_v2_native_categorical_preprocessor,
)

DEFAULT_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "xgboost_tuned_cv.json"
SECOND_CV_SEED = 999


def suggest_xgboost_params(trial: optuna.Trial) -> dict[str, Any]:
    """Define the Optuna hyperparameter search space for XGBRegressor (Native Cat)."""
    return {
        **XGBOOST_BASELINE_PARAMS,
        "n_estimators": trial.suggest_int("n_estimators", 300, 2400, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.05, 30.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "max_cat_to_onehot": trial.suggest_int("max_cat_to_onehot", 4, 16),
        "max_cat_threshold": trial.suggest_int("max_cat_threshold", 16, 128),
    }


def _precompute_native_cat_folds(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
    random_state: int,
) -> list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]:
    """Fit V2 native categorical preprocessor strictly inside each training fold once."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_arr = y.to_numpy(dtype=float)
    folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]] = []
    for tr_idx, val_idx in kf.split(X):
        prep = build_v2_native_categorical_preprocessor().fit(X.iloc[tr_idx])
        X_tr = prep.transform(X.iloc[tr_idx])
        X_val = prep.transform(X.iloc[val_idx])
        folds.append((X_tr, y_arr[tr_idx], X_val, y_arr[val_idx]))
    return folds


def tune_xgboost_cv(
    train_path: Path = V2_TRAIN_PATH,
    *,
    n_trials: int = 35,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    verify_second_seed: bool = True,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run CV-only Optuna tuning for XGBRegressor strictly on the V2 training split."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y = load_v2_train_xy(train_path)
    folds = _precompute_native_cat_folds(X, y, n_splits=n_splits, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_xgboost_params(trial)
        fold_rmses: list[float] = []
        for step, (X_tr, y_tr, X_val, y_val) in enumerate(folds):
            model = XGBRegressor(**params)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_val)
            fold_rmse = float(root_mean_squared_error(y_val, preds))
            fold_rmses.append(fold_rmse)
            trial.report(float(np.mean(fold_rmses)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_rmses))

    t0 = time.perf_counter()
    study = optuna.create_study(
        study_name="v2_xgboost_native_cat_cv",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
    )
    # Seed trial 0 with a strong, sensible regularized starting point.
    study.enqueue_trial(
        {
            "n_estimators": 1000,
            "learning_rate": 0.04,
            "max_depth": 7,
            "min_child_weight": 5.0,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "reg_lambda": 3.0,
            "reg_alpha": 0.1,
            "max_cat_to_onehot": 8,
            "max_cat_threshold": 64,
        }
    )

    def _progress_callback(study_obj: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            print(
                f"  Trial {trial.number:2d}/{n_trials} | RMSE={trial.value:.4f} "
                f"| Best={study_obj.best_value:.4f} (trial #{study_obj.best_trial.number})",
                flush=True,
            )
        elif trial.state == optuna.trial.TrialState.PRUNED:
            print(f"  Trial {trial.number:2d}/{n_trials} | PRUNED", flush=True)

    study.optimize(objective, n_trials=n_trials, callbacks=[_progress_callback])
    tuning_seconds = round(time.perf_counter() - t0, 2)

    best_params = {**XGBOOST_BASELINE_PARAMS, **study.best_trial.params}

    # Re-verify best params end-to-end via full unfitted Pipeline on seed=42 (and seed=999).
    cv_primary = run_v2_cv(
        lambda: build_xgboost_baseline_pipeline(best_params),
        X,
        y,
        model_name=f"{MODEL_NAME} (Optuna Tuned)",
        model_params=best_params,
        n_splits=n_splits,
        random_state=random_state,
    )
    cv_second: dict[str, Any] | None = None
    if verify_second_seed:
        cv_second = run_v2_cv(
            lambda: build_xgboost_baseline_pipeline(best_params),
            X,
            y,
            model_name=f"{MODEL_NAME} (Optuna Tuned, seed={SECOND_CV_SEED})",
            model_params=best_params,
            n_splits=n_splits,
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
            "best_trial_number": study.best_trial.number,
            "best_study_cv_rmse": float(study.best_value),
            "tuning_seconds": tuning_seconds,
            "sampler": "TPESampler(seed=42)",
            "pruner": "MedianPruner(n_startup_trials=8, n_warmup_steps=1)",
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
    parser = argparse.ArgumentParser(description="CV-only Optuna tuning for V2 XGBRegressor.")
    parser.add_argument("--n-trials", type=int, default=35, help="Number of Optuna trials.")
    args = parser.parse_args()

    report = tune_xgboost_cv(n_trials=args.n_trials)
    m42 = report["cv_primary_seed42"]["metrics"]
    print("\n=== XGBRegressor (Native Cat) — Optuna Tuned Summary ===", flush=True)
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
