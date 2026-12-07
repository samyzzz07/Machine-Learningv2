from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.regression.dataset_v2 import V2_TEST_PATH, V2_TRAIN_PATH  # noqa: E402
from hotel_booking.regression.models_v2.catboost_baseline import (  # noqa: E402
    CATBOOST_BASELINE_PARAMS,
    build_catboost_baseline_pipeline,
)
from hotel_booking.regression.models_v2.cv_utils import (  # noqa: E402
    V2_MODEL_RESULTS_DIR,
    load_v2_train_xy,
    save_cv_summary,
)
from hotel_booking.regression.models_v2.lightgbm_baseline import (  # noqa: E402
    LIGHTGBM_BASELINE_PARAMS,
    build_lightgbm_baseline_pipeline,
)
from hotel_booking.regression.models_v2.xgboost_baseline import (  # noqa: E402
    XGBOOST_BASELINE_PARAMS,
    build_xgboost_baseline_pipeline,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    extract_v2_xy,
    predict_adr_with_zero_rule,
)

FINAL_TEST_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "final_v2_ensemble_test_eval.json"
FINAL_TEST_PREDICTIONS_PATH = V2_MODEL_RESULTS_DIR / "final_v2_test_predictions.csv"
LOCKED_MODEL_WEIGHTS: dict[str, float] = {
    "xgboost": 1.0 / 3.0,
    "lightgbm": 1.0 / 3.0,
    "catboost": 1.0 / 3.0,
}

# Locked Optuna-tuned parameters from CV-only studies (seed=42, verified on seed=999).
TUNED_XGBOOST_PARAMS: dict[str, Any] = {
    **XGBOOST_BASELINE_PARAMS,
    "n_estimators": 2000,
    "learning_rate": 0.049529101688725506,
    "max_depth": 7,
    "min_child_weight": 1.0451329251402433,
    "subsample": 0.8573699264511041,
    "colsample_bytree": 0.5958665318096606,
    "reg_lambda": 3.5486521635412718,
    "reg_alpha": 0.6553168570797426,
    "max_cat_to_onehot": 16,
    "max_cat_threshold": 70,
}

TUNED_LIGHTGBM_PARAMS: dict[str, Any] = {
    **LIGHTGBM_BASELINE_PARAMS,
    "subsample_freq": 1,
    "n_estimators": 2500,
    "learning_rate": 0.03295461055560655,
    "num_leaves": 93,
    "max_depth": -1,
    "min_child_samples": 5,
    "subsample": 0.9091917822768282,
    "colsample_bytree": 0.880670297085551,
    "reg_lambda": 8.809519899669443,
    "reg_alpha": 0.09254669574564195,
    "cat_smooth": 7.226084244875171,
    "min_data_per_group": 28,
}

TUNED_CATBOOST_PARAMS: dict[str, Any] = {
    **CATBOOST_BASELINE_PARAMS,
    "border_count": 128,
    "iterations": 2200,
    "learning_rate": 0.06902851863975029,
    "depth": 8,
    "l2_leaf_reg": 1.0636066512540283,
    "random_strength": 2.7652378632447703,
    "rsm": 0.8997327922401265,
    "bagging_temperature": 0.21233911067827616,
}


class V2FinalEnsemble:
    """Locked 3-model equal-weight ensemble (1/3 XGBoost + 1/3 LightGBM + 1/3 CatBoost)."""
    def __init__(
        self,
        *,
        xgb_params: dict[str, Any] | None = None,
        lgb_params: dict[str, Any] | None = None,
        cb_params: dict[str, Any] | None = None,
    ) -> None:
        self.xgb_params = dict(TUNED_XGBOOST_PARAMS if xgb_params is None else xgb_params)
        self.lgb_params = dict(TUNED_LIGHTGBM_PARAMS if lgb_params is None else lgb_params)
        self.cb_params = dict(TUNED_CATBOOST_PARAMS if cb_params is None else cb_params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> V2FinalEnsemble:
        """Fit all 3 tuned pipelines on training data (each with its own fold-safe preprocessor)."""
        self.xgb_pipe_ = build_xgboost_baseline_pipeline(self.xgb_params).fit(X, y)
        self.lgb_pipe_ = build_lightgbm_baseline_pipeline(self.lgb_params).fit(X, y)
        self.cb_pipe_ = build_catboost_baseline_pipeline(self.cb_params).fit(X, y)
        return self

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return individual predictions from each of the 3 fitted pipelines."""
        return {
            "xgboost": np.asarray(self.xgb_pipe_.predict(X), dtype=float),
            "lightgbm": np.asarray(self.lgb_pipe_.predict(X), dtype=float),
            "catboost": np.asarray(self.cb_pipe_.predict(X), dtype=float),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the equal-weight (1/3, 1/3, 1/3) average prediction."""
        parts = self.predict_components(X)
        return (parts["xgboost"] + parts["lightgbm"] + parts["catboost"]) / 3.0


def predict_final_adr(X: pd.DataFrame, fitted_model: V2FinalEnsemble) -> np.ndarray:
    return predict_adr_with_zero_rule(X, fitted_model)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "median_abs_error": float(np.median(abs_errors)),
        "p90_abs_error": float(np.percentile(abs_errors, 90)),
        "mean_bias": float(np.mean(errors)),
    }


def evaluate_final_test_once(
    train_path: Path = V2_TRAIN_PATH,
    test_path: Path = V2_TEST_PATH,
    *,
    xgb_params: dict[str, Any] | None = None,
    lgb_params: dict[str, Any] | None = None,
    cb_params: dict[str, Any] | None = None,
    output_path: Path | None = FINAL_TEST_OUTPUT_PATH,
    predictions_output_path: Path | None = FINAL_TEST_PREDICTIONS_PATH,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    X_train, y_train = load_v2_train_xy(train_path)
    test_df = pd.read_csv(test_path)
    X_test, y_test = extract_v2_xy(test_df)

    y_train_arr = y_train.to_numpy(dtype=float)
    y_test_arr = y_test.to_numpy(dtype=float)

    t_fit = time.perf_counter()
    ensemble = V2FinalEnsemble(
        xgb_params=xgb_params,
        lgb_params=lgb_params,
        cb_params=cb_params,
    ).fit(X_train, y_train)
    fit_seconds = round(time.perf_counter() - t_fit, 2)

    train_parts = ensemble.predict_components(X_train)
    train_ens_pred = (
        train_parts["xgboost"] + train_parts["lightgbm"] + train_parts["catboost"]
    ) / 3.0

    test_parts = ensemble.predict_components(X_test)
    test_ens_raw = (test_parts["xgboost"] + test_parts["lightgbm"] + test_parts["catboost"]) / 3.0
    test_ens_hybrid = predict_final_adr(X_test, ensemble)

    indiv_test = {name: _regression_metrics(y_test_arr, pred) for name, pred in test_parts.items()}
    indiv_train = {
        name: _regression_metrics(y_train_arr, pred) for name, pred in train_parts.items()
    }
    ens_train_metrics = _regression_metrics(y_train_arr, train_ens_pred)
    ens_test_metrics = _regression_metrics(y_test_arr, test_ens_raw)
    ens_hybrid_metrics = _regression_metrics(y_test_arr, test_ens_hybrid)

    best_single_name = min(indiv_test, key=lambda k: indiv_test[k]["rmse"])
    report: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "final_one_time_test_evaluation",
        "locked_ensemble": {
            "name": "V2FinalEnsemble (3-Model Equal Weight)",
            "weights": LOCKED_MODEL_WEIGHTS,
            "n_train_rows": len(X_train),
            "n_test_rows": len(X_test),
            "fit_seconds": fit_seconds,
        },
        "ensemble_train": ens_train_metrics,
        "ensemble_test": {
            **ens_test_metrics,
            "generalization_gap_rmse": ens_test_metrics["rmse"] - ens_train_metrics["rmse"],
            "delta_rmse_vs_best_single_test": (
                ens_test_metrics["rmse"] - indiv_test[best_single_name]["rmse"]
            ),
            "best_single_on_test": best_single_name,
        },
        "ensemble_test_with_zero_rule": ens_hybrid_metrics,
        "individual_models_train": indiv_train,
        "individual_models_test": indiv_test,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    if output_path is not None:
        save_cv_summary(report, output_path)
    if predictions_output_path is not None:
        predictions_output_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df = pd.DataFrame(
            {
                "y_true": y_test_arr,
                "pred_xgboost": test_parts["xgboost"],
                "pred_lightgbm": test_parts["lightgbm"],
                "pred_catboost": test_parts["catboost"],
                "pred_ensemble": test_ens_raw,
                "pred_ensemble_hybrid": test_ens_hybrid,
                "residual_ensemble": test_ens_raw - y_test_arr,
                "MarketSegment": X_test["MarketSegment"].astype(str).to_numpy(),
                "ReservedRoomType": X_test["ReservedRoomType"].astype(str).to_numpy(),
                "date": test_df["date"].astype(str).to_numpy(),
            }
        )
        pred_df.to_csv(predictions_output_path, index=False)
    return report


def main() -> None:
    report = evaluate_final_test_once()
    ens_tr = report["ensemble_train"]
    ens_te = report["ensemble_test"]
    print(
        "\n=== V2 Final One-Time Test Evaluation (3-Model Equal Ensemble, 9,394 Test Rows) ===",
        flush=True,
    )
    for name in ("xgboost", "lightgbm", "catboost"):
        m = report["individual_models_test"][name]
        print(
            f"  Single {name:10s} | Test RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} "
            f"| R2={m['r2']:.4f}",
            flush=True,
        )
    print(
        f"  FINAL 3m Ensemble | Test RMSE={ens_te['rmse']:.4f} | MAE={ens_te['mae']:.4f} "
        f"| R2={ens_te['r2']:.4f} | MedianAE={ens_te['median_abs_error']:.4f} "
        f"| P90AE={ens_te['p90_abs_error']:.4f}",
        flush=True,
    )
    print(
        f"  Train vs Test     | Train RMSE={ens_tr['rmse']:.4f} | Test RMSE={ens_te['rmse']:.4f} "
        f"| vs Best Single ({ens_te['best_single_on_test']}): "
        f"{ens_te['delta_rmse_vs_best_single_test']:+.4f}",
        flush=True,
    )
    print(f"  Saved report      : {FINAL_TEST_OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
