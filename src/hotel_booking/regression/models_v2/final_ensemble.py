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

from hotel_booking.leakage.audit import run_leakage_checks  # noqa: E402
from hotel_booking.leakage.report import write_leakage_report  # noqa: E402
from hotel_booking.regression.dataset_v2 import (  # noqa: E402
    V2_METADATA_PATH,
    V2_TEST_PATH,
    V2_TRAIN_PATH,
)
from hotel_booking.regression.models_v2.catboost_tuned import (  # noqa: E402
    CATBOOST_TUNED_PARAMS,
    build_catboost_tuned_pipeline,
)
from hotel_booking.regression.models_v2.cv_utils import (  # noqa: E402
    V2_MODEL_RESULTS_DIR,
    load_v2_train_xy,
    save_cv_summary,
    verify_v2_split_integrity,
)
from hotel_booking.regression.models_v2.ensembles import (  # noqa: E402
    L1SimplexBlender,
    MedianVotingRegressor,
    OOFStackingRegressor,
    ShrunkL1SimplexBlender,
    TrimmedMeanVotingRegressor,
    WeightedAverageRegressor,
    write_holdout_diagnostics,
)
from hotel_booking.regression.models_v2.hgbr_tuned import (  # noqa: E402
    HGBR_TUNED_PARAMS,
    build_hgbr_tuned_pipeline,
)
from hotel_booking.regression.models_v2.lightgbm_tuned import (  # noqa: E402
    LIGHTGBM_TUNED_PARAMS,
    build_lightgbm_tuned_pipeline,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    extract_v2_xy,
    predict_adr_with_zero_rule,
)

FINAL_TEST_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "final_v2_ensemble_test_eval.json"
FINAL_TEST_PREDICTIONS_PATH = V2_MODEL_RESULTS_DIR / "final_v2_test_predictions.csv"

LOCKED_MODEL_WEIGHTS: dict[str, float] = {
    "hgbr": 1.0 / 3.0,
    "catboost": 1.0 / 3.0,
    "lightgbm": 1.0 / 3.0,
}

TUNED_HGBR_PARAMS: dict[str, Any] = dict(HGBR_TUNED_PARAMS)
TUNED_CATBOOST_PARAMS: dict[str, Any] = dict(CATBOOST_TUNED_PARAMS)
TUNED_LIGHTGBM_PARAMS: dict[str, Any] = dict(LIGHTGBM_TUNED_PARAMS)


class V2FinalEnsemble:
    """Locked equal-weight ensemble: HGBR + CatBoost + LightGBM."""

    def __init__(
        self,
        *,
        hgbr_params: dict[str, Any] | None = None,
        cb_params: dict[str, Any] | None = None,
        lgb_params: dict[str, Any] | None = None,
    ) -> None:
        self.hgbr_params = dict(TUNED_HGBR_PARAMS if hgbr_params is None else hgbr_params)
        self.cb_params = dict(TUNED_CATBOOST_PARAMS if cb_params is None else cb_params)
        self.lgb_params = dict(TUNED_LIGHTGBM_PARAMS if lgb_params is None else lgb_params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> V2FinalEnsemble:
        """Fit all three tuned pipelines on the supplied training data."""
        self.hgbr_pipe_ = build_hgbr_tuned_pipeline(self.hgbr_params).fit(X, y)
        self.cb_pipe_ = build_catboost_tuned_pipeline(self.cb_params).fit(X, y)
        self.lgb_pipe_ = build_lightgbm_tuned_pipeline(self.lgb_params).fit(X, y)
        return self

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return predictions from each fitted model."""
        return {
            "hgbr": np.asarray(self.hgbr_pipe_.predict(X), dtype=float),
            "catboost": np.asarray(self.cb_pipe_.predict(X), dtype=float),
            "lightgbm": np.asarray(self.lgb_pipe_.predict(X), dtype=float),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the average prediction from the three models."""
        predictions = self.predict_components(X)
        return (
            predictions["hgbr"]
            + predictions["catboost"]
            + predictions["lightgbm"]
        ) / 3.0


def predict_final_adr(X: pd.DataFrame, fitted_model: V2FinalEnsemble) -> np.ndarray:
    """Apply the zero-ADR business rule to the final ensemble's predictions."""
    return predict_adr_with_zero_rule(X, fitted_model)


def build_v2_ensemble(
    strategy: str = "equal",
    *,
    estimators: list[tuple[str, Any]] | None = None,
    weights: list[float] | np.ndarray | None = None,
    trim_count: int = 1,
    shrinkage: float = 0.25,
    min_oof_rows: int = 60,
    cv_mode: str = "kfold",
    n_splits: int = 4,
    grouping_mode: str = "v2",
    min_train_checkout_days: int = 0,
    seed: int = 42,
) -> Any:
    """Build the requested ensemble strategy using the supplied estimators."""
    if estimators is None:
        if strategy == "equal":
            return V2FinalEnsemble()

        estimators = [
            ("hgbr", build_hgbr_tuned_pipeline()),
            ("catboost", build_catboost_tuned_pipeline()),
            ("lightgbm", build_lightgbm_tuned_pipeline()),
        ]

    if strategy == "equal":
        return WeightedAverageRegressor(estimators=estimators, weights=None)
    if strategy == "weighted":
        return WeightedAverageRegressor(estimators=estimators, weights=weights)
    if strategy == "median":
        return MedianVotingRegressor(estimators=estimators)
    if strategy == "trimmed_mean":
        return TrimmedMeanVotingRegressor(
            estimators=estimators,
            trim_count=trim_count,
        )

    shared_cv_args = {
        "estimators": estimators,
        "cv_mode": cv_mode,
        "n_splits": n_splits,
        "grouping_mode": grouping_mode,
        "min_train_checkout_days": min_train_checkout_days,
        "seed": seed,
    }
    if strategy == "stacking":
        return OOFStackingRegressor(**shared_cv_args)
    if strategy == "l1_blend":
        return L1SimplexBlender(**shared_cv_args)
    if strategy == "shrunk_l1_blend":
        return ShrunkL1SimplexBlender(
            **shared_cv_args,
            shrinkage=shrinkage,
            min_oof_rows=min_oof_rows,
        )

    raise ValueError(f"Unsupported ensemble strategy {strategy!r}.")


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    absolute_errors = np.abs(errors)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "median_abs_error": float(np.median(absolute_errors)),
        "p90_abs_error": float(np.percentile(absolute_errors, 90)),
        "mean_bias": float(np.mean(errors)),
    }


def evaluate_final_test_once(
    train_path: Path = V2_TRAIN_PATH,
    test_path: Path = V2_TEST_PATH,
    *,
    hgbr_params: dict[str, Any] | None = None,
    cb_params: dict[str, Any] | None = None,
    lgb_params: dict[str, Any] | None = None,
    output_path: Path | None = FINAL_TEST_OUTPUT_PATH,
    predictions_output_path: Path | None = FINAL_TEST_PREDICTIONS_PATH,
    metadata_path: Path = V2_METADATA_PATH,
    split_mode: str = "v2",
    grouping_mode: str = "v2",
    feature_contract: str = "v2",
    leakage_mode: str = "warn",
    leakage_report_dir: Path | None = None,
    write_diagnostics: bool = False,
) -> dict[str, Any]:
    """Fit on all training rows and evaluate the locked ensemble once on the holdout."""
    start_time = time.perf_counter()

    # Verify the split files before loading or evaluating the holdout.
    train_sha = verify_v2_split_integrity(
        train_path,
        expected_role="train",
        metadata_path=metadata_path,
    )
    test_sha = verify_v2_split_integrity(
        test_path,
        expected_role="test",
        metadata_path=metadata_path,
    )
    if train_sha == test_sha:
        raise ValueError("Train and test files have identical SHA-256 hashes.")

    X_train, y_train = load_v2_train_xy(
        train_path,
        metadata_path=metadata_path,
    )
    test_df = pd.read_csv(test_path)
    X_test, y_test = extract_v2_xy(test_df)

    leakage_audit = run_leakage_checks(
        X_train,
        X_test,
        y_train,
        y_test,
        feature_contract=feature_contract,
        split_mode=split_mode,
        grouping_mode=grouping_mode,
        enforce_mode=leakage_mode,
        check_untrimmed_test=True,
    )
    if leakage_report_dir is not None:
        write_leakage_report(leakage_audit, leakage_report_dir)

    y_train_values = y_train.to_numpy(dtype=float)
    y_test_values = y_test.to_numpy(dtype=float)

    fit_start = time.perf_counter()
    ensemble = V2FinalEnsemble(
        hgbr_params=hgbr_params,
        cb_params=cb_params,
        lgb_params=lgb_params,
    ).fit(X_train, y_train)
    fit_seconds = round(time.perf_counter() - fit_start, 2)

    train_parts = ensemble.predict_components(X_train)
    test_parts = ensemble.predict_components(X_test)

    train_ensemble_raw = (
        train_parts["hgbr"] + train_parts["catboost"] + train_parts["lightgbm"]
    ) / 3.0
    test_ensemble_raw = np.clip(
        (test_parts["hgbr"] + test_parts["catboost"] + test_parts["lightgbm"]) / 3.0,
        0.0,
        None,
    )
    test_ensemble_hybrid = predict_final_adr(X_test, ensemble)

    # Keep the paid-only and full-test metrics separate.
    paid_mask = y_test_values > 0
    zero_mask = ~paid_mask
    train_max_adr = float(np.max(y_train_values))
    paid_within_train_iqr_mask = paid_mask & (y_test_values <= train_max_adr)

    individual_train = {
        name: _regression_metrics(y_train_values, predictions)
        for name, predictions in train_parts.items()
    }

    fitted_pipelines = {
        "hgbr": ensemble.hgbr_pipe_,
        "catboost": ensemble.cb_pipe_,
        "lightgbm": ensemble.lgb_pipe_,
    }
    individual_test_all = {
        name: _regression_metrics(
            y_test_values,
            predict_adr_with_zero_rule(X_test, fitted_pipelines[name]),
        )
        for name in ("hgbr", "catboost", "lightgbm")
    }
    individual_test_paid = {
        name: _regression_metrics(
            y_test_values[paid_mask],
            np.clip(predictions[paid_mask], 0.0, None),
        )
        for name, predictions in test_parts.items()
    }

    ensemble_train_metrics = _regression_metrics(y_train_values, train_ensemble_raw)
    ensemble_test_no_rule = _regression_metrics(y_test_values, test_ensemble_raw)
    ensemble_test_hybrid = _regression_metrics(y_test_values, test_ensemble_hybrid)
    ensemble_paid_metrics = _regression_metrics(
        y_test_values[paid_mask],
        test_ensemble_hybrid[paid_mask],
    )

    if np.any(paid_within_train_iqr_mask):
        ensemble_paid_within_iqr = _regression_metrics(
            y_test_values[paid_within_train_iqr_mask],
            test_ensemble_hybrid[paid_within_train_iqr_mask],
        )
    else:
        ensemble_paid_within_iqr = ensemble_paid_metrics

    if np.any(zero_mask):
        zero_adr_metrics = {
            "n_rows": int(np.sum(zero_mask)),
            "rmse_no_zero_rule": float(
                root_mean_squared_error(
                    y_test_values[zero_mask],
                    test_ensemble_raw[zero_mask],
                )
            ),
            "rmse_with_zero_rule": float(
                root_mean_squared_error(
                    y_test_values[zero_mask],
                    test_ensemble_hybrid[zero_mask],
                )
            ),
            "exact_zero_predictions_pct": round(
                float(np.mean(test_ensemble_hybrid[zero_mask] == 0.0) * 100.0),
                2,
            ),
        }
    else:
        zero_adr_metrics = {"n_rows": 0}

    best_single_paid = min(
        individual_test_paid,
        key=lambda name: individual_test_paid[name]["rmse"],
    )
    generalization_gap = ensemble_paid_metrics["rmse"] - ensemble_train_metrics["rmse"]
    relative_gap_pct = (
        generalization_gap / max(ensemble_paid_metrics["rmse"], 1e-9)
    ) * 100.0

    report: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "final_one_time_test_evaluation_zero_leakage",
        "integrity": {
            "train_sha256": train_sha,
            "test_sha256": test_sha,
            "hashes_verified": metadata_path.exists(),
        },
        "locked_ensemble": {
            "name": "V2FinalEnsemble (3-Model Equal Weight, <=15% Relative Gap)",
            "weights": LOCKED_MODEL_WEIGHTS,
            "n_train_rows": len(X_train),
            "n_test_rows": len(X_test),
            "n_test_paid_rows": int(np.sum(paid_mask)),
            "n_test_zero_adr_rows": int(np.sum(zero_mask)),
            "n_test_above_train_max_adr": int(
                np.sum(paid_mask & (y_test_values > train_max_adr))
            ),
            "fit_seconds": fit_seconds,
        },
        "ensemble_train": ensemble_train_metrics,
        "ensemble_test": {
            **ensemble_paid_metrics,
            "generalization_gap_rmse": generalization_gap,
            "rel_gap_test_pct": round(relative_gap_pct, 2),
            "delta_rmse_vs_best_single_test": (
                ensemble_paid_metrics["rmse"]
                - individual_test_paid[best_single_paid]["rmse"]
            ),
            "best_single_on_test": best_single_paid,
        },
        "ensemble_test_paid_within_train_iqr": ensemble_paid_within_iqr,
        "ensemble_test_with_zero_rule": ensemble_test_hybrid,
        "ensemble_test_all_no_zero_rule": ensemble_test_no_rule,
        "zero_adr_test_subset": zero_adr_metrics,
        "individual_models_train": individual_train,
        "individual_models_test": individual_test_paid,
        "individual_models_test_all_hybrid": individual_test_all,
        "leakage_audit": leakage_audit,
        "total_seconds": round(time.perf_counter() - start_time, 2),
    }

    if write_diagnostics and (
        leakage_report_dir is not None or output_path is not None
    ):
        diagnostics_dir = (
            Path(leakage_report_dir)
            if leakage_report_dir is not None
            else Path(output_path).parent
        )
        diagnostic_paths = write_holdout_diagnostics(
            "v2_final_ensemble",
            ensemble,
            X_test,
            y_test,
            diagnostics_dir,
        )
        report["diagnostics_paths"] = {
            name: str(path) for name, path in diagnostic_paths.items()
        }

    if output_path is not None:
        save_cv_summary(report, output_path)

    if predictions_output_path is not None:
        predictions_output_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_df = pd.DataFrame(
            {
                "y_true": y_test_values,
                "pred_hgbr": test_parts["hgbr"],
                "pred_catboost": test_parts["catboost"],
                "pred_lightgbm": test_parts["lightgbm"],
                "pred_ensemble": test_ensemble_raw,
                "pred_ensemble_hybrid": test_ensemble_hybrid,
                "residual_ensemble": test_ensemble_hybrid - y_test_values,
                "MarketSegment": X_test["MarketSegment"].astype(str).to_numpy(),
                "ReservedRoomType": X_test["ReservedRoomType"].astype(str).to_numpy(),
                "date": test_df["date"].astype(str).to_numpy(),
            }
        )
        predictions_df.to_csv(predictions_output_path, index=False)

    return report


def main() -> None:
    report = evaluate_final_test_once()
    ensemble_train = report["ensemble_train"]
    ensemble_paid = report["ensemble_test"]
    ensemble_iqr = report["ensemble_test_paid_within_train_iqr"]
    ensemble_all_hybrid = report["ensemble_test_with_zero_rule"]
    ensemble_all_raw = report["ensemble_test_all_no_zero_rule"]
    zero_subset = report["zero_adr_test_subset"]
    metadata = report["locked_ensemble"]

    print(
        f"\n=== V2 Zero-Leakage Holdout Test Evaluation "
        f"(n_train={metadata['n_train_rows']:,}, "
        f"n_test={metadata['n_test_rows']:,} untrimmed) ===",
        flush=True,
    )

    for name in ("hgbr", "catboost", "lightgbm"):
        test_metrics = report["individual_models_test"][name]
        train_metrics = report["individual_models_train"][name]
        relative_gap = (
            (test_metrics["rmse"] - train_metrics["rmse"])
            / test_metrics["rmse"]
            * 100.0
        )
        print(
            f"  Single {name:10s} (Paid) | Train={train_metrics['rmse']:.4f} "
            f"| Test={test_metrics['rmse']:.4f} "
            f"| Gap={test_metrics['rmse'] - train_metrics['rmse']:+.4f} "
            f"({relative_gap:+.1f}%) | MAE={test_metrics['mae']:.4f} "
            f"| R2={test_metrics['r2']:.4f}",
            flush=True,
        )

    print(
        f"  FINAL Ensemble (Paid, n={metadata['n_test_paid_rows']:,}) "
        f"| Train={ensemble_train['rmse']:.4f} "
        f"| Test={ensemble_paid['rmse']:.4f} "
        f"| Gap={ensemble_paid['generalization_gap_rmse']:+.4f} "
        f"({ensemble_paid['rel_gap_test_pct']:+.1f}%) "
        f"| MAE={ensemble_paid['mae']:.4f} | R2={ensemble_paid['r2']:.4f} "
        f"| MedAE={ensemble_paid['median_abs_error']:.4f}",
        flush=True,
    )
    print(
        f"  FINAL Ensemble (Paid <= Train IQR) "
        f"| Test={ensemble_iqr['rmse']:.4f} "
        f"| MAE={ensemble_iqr['mae']:.4f} | R2={ensemble_iqr['r2']:.4f}",
        flush=True,
    )
    print(
        f"  FINAL Ensemble (ALL Untrimmed, Hybrid) "
        f"| Test={ensemble_all_hybrid['rmse']:.4f} "
        f"(No-Rule={ensemble_all_raw['rmse']:.4f}) "
        f"| MAE={ensemble_all_hybrid['mae']:.4f} "
        f"| R2={ensemble_all_hybrid['r2']:.4f}",
        flush=True,
    )

    if zero_subset.get("n_rows", 0) > 0:
        print(
            f"  Zero-ADR Test Subset (n={zero_subset['n_rows']}) "
            f"| No-Rule RMSE={zero_subset['rmse_no_zero_rule']:.2f} "
            f"-> Hybrid RMSE={zero_subset['rmse_with_zero_rule']:.2f} "
            f"({zero_subset['exact_zero_predictions_pct']:.1f}% exact 0.0)",
            flush=True,
        )

    print(f"  Saved report      : {FINAL_TEST_OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
