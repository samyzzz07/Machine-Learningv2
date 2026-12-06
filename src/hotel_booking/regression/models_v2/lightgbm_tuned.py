"""Tuned Model 2: Optuna-tuned LGBMRegressor with native categorical handling on V2.

Edit any value in ``LIGHTGBM_TUNED_PARAMS`` below and run this file directly to evaluate
via 5-fold KFold CV strictly on ``regression_v2_train.csv`` (held-out test untouched).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline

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
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    build_v2_native_categorical_preprocessor,
    predict_adr_with_zero_rule,
)

MODEL_NAME = "LGBMRegressor (Tuned)"
DEFAULT_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "lightgbm_tuned_eval_cv.json"

LIGHTGBM_TUNED_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "n_estimators": 2500,
    "learning_rate": 0.03295461055560655,
    "num_leaves": 93,
    "max_depth": -1,
    "min_child_samples": 5,
    "subsample": 0.9091917822768282,
    "subsample_freq": 1,
    "colsample_bytree": 0.880670297085551,
    "reg_lambda": 8.809519899669443,
    "reg_alpha": 0.09254669574564195,
    "cat_smooth": 7.226084244875171,
    "min_data_per_group": 28,
    "random_state": DEFAULT_RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}


def build_lightgbm_tuned_pipeline(
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Return an unfitted V2 tuned LightGBM pipeline using ``LGBMRegressor(**params)``."""
    effective_params = dict(LIGHTGBM_TUNED_PARAMS)
    if params:
        effective_params.update(params)
    model = LGBMRegressor(**effective_params)
    return Pipeline(
        [
            ("preprocessor", build_v2_native_categorical_preprocessor()),
            ("model", model),
        ]
    )


def predict_lightgbm_tuned_adr(X: pd.DataFrame, fitted_pipeline: Pipeline) -> np.ndarray:
    """Predict ADR using the hybrid business rule (Complementary / 0-night -> 0.0, else LGBM)."""
    return predict_adr_with_zero_rule(X, fitted_pipeline)


def run_lightgbm_tuned_cv(
    train_path: Path = V2_TRAIN_PATH,
    *,
    params: dict[str, Any] | None = None,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run 5-fold KFold CV for tuned LightGBM strictly on the V2 training split."""
    effective_params = dict(LIGHTGBM_TUNED_PARAMS)
    if params:
        effective_params.update(params)

    X, y = load_v2_train_xy(train_path)
    summary = run_v2_cv(
        lambda: build_lightgbm_tuned_pipeline(effective_params),
        X,
        y,
        model_name=MODEL_NAME,
        model_params=effective_params,
        n_splits=n_splits,
        random_state=random_state,
    )
    summary["stage"] = "tuned_cv_eval"
    if output_path is not None:
        save_cv_summary(summary, output_path)
    return summary


if __name__ == "__main__":
    result = run_lightgbm_tuned_cv()
    m = result["metrics"]
    print(
        f"{result['model']} (5-fold CV, n={result['cv_protocol']['n_train_rows']}):\n"
        f"  Train RMSE : {m['train_rmse_mean']:.4f}\n"
        f"  Val RMSE   : {m['val_rmse_mean']:.4f} +/- {m['val_rmse_std']:.4f} "
        f"(gap {m['overfit_gap_rmse']:.2f})\n"
        f"  Val MAE    : {m['val_mae_mean']:.4f} +/- {m['val_mae_std']:.4f}\n"
        f"  Val R2     : {m['val_r2_mean']:.4f} +/- {m['val_r2_std']:.4f}\n"
        f"  Total time : {m['total_seconds']:.2f}s\n"
        f"  Saved JSON : {DEFAULT_OUTPUT_PATH}"
    )
