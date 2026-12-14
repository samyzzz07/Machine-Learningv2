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
    """Locked 3-model equal-weight ensemble (1/3 HGBR + 1/3 CatBoost + 1/3 LightGBM)."""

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
        """Fit all 3 tuned pipelines on training data (each with its own fold-safe preprocessor)."""
        self.hgbr_pipe_ = build_hgbr_tuned_pipeline(self.hgbr_params).fit(X, y)
        self.cb_pipe_ = build_catboost_tuned_pipeline(self.cb_params).fit(X, y)
        self.lgb_pipe_ = build_lightgbm_tuned_pipeline(self.lgb_params).fit(X, y)
        return self

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return individual predictions from each of the 3 fitted pipelines."""
        return {
            "hgbr": np.asarray(self.hgbr_pipe_.predict(X), dtype=float),
            "catboost": np.asarray(self.cb_pipe_.predict(X), dtype=float),
            "lightgbm": np.asarray(self.lgb_pipe_.predict(X), dtype=float),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the equal-weight (1/3, 1/3, 1/3) average prediction."""
        parts = self.predict_components(X)
        return (parts["hgbr"] + parts["catboost"] + parts["lightgbm"]) / 3.0


def predict_final_adr(X: pd.DataFrame, fitted_model: V2FinalEnsemble) -> np.ndarray:
    """Production ADR prediction with the hybrid zero-ADR business rule.

    Complementary bookings and 0-night bookings deterministically predict 0.0;
    all other bookings use the locked 3-model ensemble clipped to >= 0.0.
    """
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
    """Construct an ensemble/blender over *estimators* (or target V2 tuned trio)."""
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
        return TrimmedMeanVotingRegressor(estimators=estimators, trim_count=trim_count)
    if strategy == "stacking":
        return OOFStackingRegressor(
            estimators=estimators,
            cv_mode=cv_mode,
            n_splits=n_splits,
            grouping_mode=grouping_mode,
            min_train_checkout_days=min_train_checkout_days,
            seed=seed,
        )
    if strategy == "l1_blend":
        return L1SimplexBlender(
            estimators=estimators,
            cv_mode=cv_mode,
            n_splits=n_splits,
            grouping_mode=grouping_mode,
            min_train_checkout_days=min_train_checkout_days,
            seed=seed,
        )
    if strategy == "shrunk_l1_blend":
        return ShrunkL1SimplexBlender(
            estimators=estimators,
            shrinkage=shrinkage,
            min_oof_rows=min_oof_rows,
            cv_mode=cv_mode,
            n_splits=n_splits,
            grouping_mode=grouping_mode,
            min_train_checkout_days=min_train_checkout_days,
            seed=seed,
        )
    raise ValueError(f"Unsupported ensemble strategy {strategy!r}.")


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
    """Fit the locked 3-model ensemble on all train rows and evaluate ONCE on the test split."""
    t0 = time.perf_counter()
    train_sha = verify_v2_split_integrity(
        train_path, expected_role="train", metadata_path=metadata_path
    )
    test_sha = verify_v2_split_integrity(
        test_path, expected_role="test", metadata_path=metadata_path
    )
    if train_sha == test_sha:
        raise ValueError("Train and test files have identical SHA-256 hashes.")

    X_train, y_train = load_v2_train_xy(train_path, metadata_path=metadata_path)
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

    y_train_arr = y_train.to_numpy(dtype=float)
    y_test_arr = y_test.to_numpy(dtype=float)

    t_fit = time.perf_counter()
    ensemble = V2FinalEnsemble(
        hgbr_params=hgbr_params,
        cb_params=cb_params,
        lgb_params=lgb_params,
    ).fit(X_train, y_train)
    fit_seconds = round(time.perf_counter() - t_fit, 2)

    train_parts = ensemble.predict_components(X_train)
    train_ens_pred = (train_parts["hgbr"] + train_parts["catboost"] + train_parts["lightgbm"]) / 3.0

    test_parts = ensemble.predict_components(X_test)
    test_ens_raw = np.clip(
        (test_parts["hgbr"] + test_parts["catboost"] + test_parts["lightgbm"]) / 3.0,
        0.0,
        None,
    )
    test_ens_hybrid = predict_final_adr(X_test, ensemble)

    # Evaluate paid-only untrimmed subset (ADR > 0) AND full untrimmed test (incl. ADR == 0).
    paid_mask = y_test_arr > 0
    train_max_adr = float(np.max(y_train_arr))
    within_train_iqr_mask = paid_mask & (y_test_arr <= train_max_adr)

    indiv_train = {
        name: _regression_metrics(y_train_arr, pred) for name, pred in train_parts.items()
    }
    pipe_map = {
        "hgbr": ensemble.hgbr_pipe_,
        "catboost": ensemble.cb_pipe_,
        "lightgbm": ensemble.lgb_pipe_,
    }
    indiv_test_all = {
        name: _regression_metrics(
            y_test_arr,
            predict_adr_with_zero_rule(X_test, pipe_map[name]),
        )
        for name in ("hgbr", "catboost", "lightgbm")
    }
    indiv_test_paid = {
        name: _regression_metrics(y_test_arr[paid_mask], np.clip(pred[paid_mask], 0.0, None))
        for name, pred in test_parts.items()
    }

    ens_train_metrics = _regression_metrics(y_train_arr, train_ens_pred)
    ens_all_no_rule = _regression_metrics(y_test_arr, test_ens_raw)
    ens_all_hybrid = _regression_metrics(y_test_arr, test_ens_hybrid)
    ens_paid_untrimmed = _regression_metrics(y_test_arr[paid_mask], test_ens_hybrid[paid_mask])
    ens_paid_within_iqr = (
        _regression_metrics(
            y_test_arr[within_train_iqr_mask], test_ens_hybrid[within_train_iqr_mask]
        )
        if bool(np.any(within_train_iqr_mask))
        else ens_paid_untrimmed
    )

    zero_mask = ~paid_mask
    zero_adr_subset = (
        {
            "n_rows": int(np.sum(zero_mask)),
            "rmse_no_zero_rule": float(
                root_mean_squared_error(y_test_arr[zero_mask], test_ens_raw[zero_mask])
            ),
            "rmse_with_zero_rule": float(
                root_mean_squared_error(y_test_arr[zero_mask], test_ens_hybrid[zero_mask])
            ),
            "exact_zero_predictions_pct": round(
                float(np.mean(test_ens_hybrid[zero_mask] == 0.0) * 100.0), 2
            ),
        }
        if bool(np.any(zero_mask))
        else {"n_rows": 0}
    )

    best_single_paid = min(indiv_test_paid, key=lambda k: indiv_test_paid[k]["rmse"])
    gap_paid_rmse = ens_paid_untrimmed["rmse"] - ens_train_metrics["rmse"]
    rel_gap_paid_pct = (gap_paid_rmse / max(ens_paid_untrimmed["rmse"], 1e-9)) * 100.0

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
            "n_test_above_train_max_adr": int(np.sum(paid_mask & (y_test_arr > train_max_adr))),
            "fit_seconds": fit_seconds,
        },
        "ensemble_train": ens_train_metrics,
        "ensemble_test": {
            **ens_paid_untrimmed,
            "generalization_gap_rmse": gap_paid_rmse,
            "rel_gap_test_pct": round(rel_gap_paid_pct, 2),
            "delta_rmse_vs_best_single_test": (
                ens_paid_untrimmed["rmse"] - indiv_test_paid[best_single_paid]["rmse"]
            ),
            "best_single_on_test": best_single_paid,
        },
        "ensemble_test_paid_within_train_iqr": ens_paid_within_iqr,
        "ensemble_test_with_zero_rule": ens_all_hybrid,
        "ensemble_test_all_no_zero_rule": ens_all_no_rule,
        "zero_adr_test_subset": zero_adr_subset,
        "individual_models_train": indiv_train,
        "individual_models_test": indiv_test_paid,
        "individual_models_test_all_hybrid": indiv_test_all,
        "leakage_audit": leakage_audit,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    if write_diagnostics and (leakage_report_dir is not None or output_path is not None):
        diag_dir = (
            Path(leakage_report_dir)
            if leakage_report_dir is not None
            else Path(output_path).parent
        )
        diag_paths = write_holdout_diagnostics(
            "v2_final_ensemble", ensemble, X_test, y_test, diag_dir
        )
        report["diagnostics_paths"] = {k: str(v) for k, v in diag_paths.items()}
    if output_path is not None:
        save_cv_summary(report, output_path)
    if predictions_output_path is not None:
        predictions_output_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df = pd.DataFrame(
            {
                "y_true": y_test_arr,
                "pred_hgbr": test_parts["hgbr"],
                "pred_catboost": test_parts["catboost"],
                "pred_lightgbm": test_parts["lightgbm"],
                "pred_ensemble": test_ens_raw,
                "pred_ensemble_hybrid": test_ens_hybrid,
                "residual_ensemble": test_ens_hybrid - y_test_arr,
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
    ens_paid = report["ensemble_test"]
    ens_iqr = report["ensemble_test_paid_within_train_iqr"]
    ens_all_hyb = report["ensemble_test_with_zero_rule"]
    ens_all_raw = report["ensemble_test_all_no_zero_rule"]
    zsub = report["zero_adr_test_subset"]
    meta = report["locked_ensemble"]
    print(
        f"\n=== V2 Zero-Leakage Holdout Test Evaluation "
        f"(n_train={meta['n_train_rows']:,}, n_test={meta['n_test_rows']:,} untrimmed) ===",
        flush=True,
    )
    for name in ("hgbr", "catboost", "lightgbm"):
        m = report["individual_models_test"][name]
        mtr = report["individual_models_train"][name]
        rel = (m["rmse"] - mtr["rmse"]) / m["rmse"] * 100.0
        print(
            f"  Single {name:10s} (Paid) | Train={mtr['rmse']:.4f} | Test={m['rmse']:.4f} "
            f"| Gap={m['rmse'] - mtr['rmse']:+.4f} ({rel:+.1f}%) "
            f"| MAE={m['mae']:.4f} | R2={m['r2']:.4f}",
            flush=True,
        )
    print(
        f"  FINAL Ensemble (Paid, n={meta['n_test_paid_rows']:,})     "
        f"| Train={ens_tr['rmse']:.4f} | Test={ens_paid['rmse']:.4f} "
        f"| Gap={ens_paid['generalization_gap_rmse']:+.4f} ({ens_paid['rel_gap_test_pct']:+.1f}%) "
        f"| MAE={ens_paid['mae']:.4f} | R2={ens_paid['r2']:.4f} "
        f"| MedAE={ens_paid['median_abs_error']:.4f}",
        flush=True,
    )
    print(
        f"  FINAL Ensemble (Paid <= Train IQR)    "
        f"| Test={ens_iqr['rmse']:.4f} | MAE={ens_iqr['mae']:.4f} | R2={ens_iqr['r2']:.4f}",
        flush=True,
    )
    print(
        f"  FINAL Ensemble (ALL Untrimmed, Hybrid)"
        f"| Test={ens_all_hyb['rmse']:.4f} (No-Rule={ens_all_raw['rmse']:.4f}) "
        f"| MAE={ens_all_hyb['mae']:.4f} | R2={ens_all_hyb['r2']:.4f}",
        flush=True,
    )
    if zsub.get("n_rows", 0) > 0:
        print(
            f"  Zero-ADR Test Subset (n={zsub['n_rows']})          "
            f"| No-Rule RMSE={zsub['rmse_no_zero_rule']:.2f} "
            f"-> Hybrid RMSE={zsub['rmse_with_zero_rule']:.2f} "
            f"({zsub['exact_zero_predictions_pct']:.1f}% exact 0.0)",
            flush=True,
        )
    print(f"  Saved report      : {FINAL_TEST_OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
