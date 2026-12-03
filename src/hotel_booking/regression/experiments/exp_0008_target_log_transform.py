"""EXP-0008: ADR target log-transformation (log1p / expm1) sensitivity experiment.

Compares training directly on ``ADR`` vs. training on ``log1p(ADR)`` (with
``expm1`` inverse transformation prior to scoring on the original ADR scale)
for ``XGBRegressor`` and ``RandomForestRegressor`` using V1 + ``TotalNights`` /
``TotalGuests`` and the exact EXP-0006 5-fold ``GroupKFold`` splits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.regression.baseline_comparison import (  # noqa: E402
    DEFAULT_CV_FOLDS,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SPLIT_FILENAME,
    DEFAULT_TEST_SIZE,
    build_baseline_models,
    default_seed,
    get_or_create_split,
)
from hotel_booking.regression.experiments.exp_0003_xgboost_baseline import (  # noqa: E402
    _extract_effective_xgb_params,
    _json_safe_params,
    build_xgboost_baseline,
)
from hotel_booking.regression.experiments.exp_0005_derived_features import (  # noqa: E402
    build_exp_0005_preprocessor,
)
from hotel_booking.regression.experiments.exp_0006_grouped_cv import (  # noqa: E402
    build_and_verify_grouped_folds,
)
from hotel_booking.regression.experiments.exp_0007_adr_zero_sensitivity import (  # noqa: E402
    _aggregate_subset_folds,
    compute_subset_metrics,
)
from hotel_booking.regression.experiments.experiment_journal import (  # noqa: E402
    DEFAULT_JOURNAL_DIR,
    EXPERIMENTS_SUBDIR,
    capture_reproducibility_context,
    register_experiment,
)
from models.shared.preprocessing.regression import (  # noqa: E402
    CLEANED_PATH,
    FEATURES,
    TARGET,
    get_xy,
)

EXPERIMENT_ID = "EXP-0008"
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0008"
EXP_CSV_FILENAME = "exp_0008_cv_results.csv"
EXP_JSON_FILENAME = "exp_0008_cv_results.json"
EXP_MD_FILENAME = "exp_0008_comparison.md"

MODEL_ORDER = ("XGBRegressor", "RandomForestRegressor")
TARGET_CONDITIONS: tuple[tuple[str, bool], ...] = (
    ("original_target", False),
    ("log1p_target", True),
)


def transform_target_log1p(y: Any) -> np.ndarray:
    """Validate finite, non-negative ADR values and return ``np.log1p(y)``."""
    arr = np.asarray(y, dtype=float)
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"Target contains {n_bad} non-finite values before log1p.")
    if (arr < 0.0).any():
        min_val = float(np.min(arr))
        raise ValueError(
            f"Target contains negative values (min={min_val}); cannot apply log1p."
        )
    return np.log1p(arr)


def inverse_transform_target_expm1(y_log: Any) -> np.ndarray:
    """Convert log-space predictions back to ADR units via ``np.expm1`` without clipping."""
    arr = np.asarray(y_log, dtype=float)
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"Log-space predictions contain {n_bad} non-finite values.")
    with np.errstate(over="ignore"):
        out = np.expm1(arr)
    if not np.isfinite(out).all():
        n_bad = int((~np.isfinite(out)).sum())
        raise ValueError(
            f"Inverse-transformed expm1 predictions contain {n_bad} non-finite values "
            f"(max log prediction={float(np.max(arr)):.4f})."
        )
    return out


def _config_label(model_name: str, condition_key: str) -> str:
    return f"{model_name} (V1 + Derived, {condition_key})"


def _build_estimators(seed: int) -> dict[str, Any]:
    baselines = build_baseline_models(seed=seed)
    return {
        "XGBRegressor": build_xgboost_baseline(seed=seed),
        "RandomForestRegressor": baselines["RandomForestRegressor"],
    }


def evaluate_target_log_transform(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fold_digest: str,
    seed: int = 42,
    estimators: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compare original ADR vs log1p(ADR) target across identical GroupKFold splits."""
    y_arr = np.asarray(y_train, dtype=float)
    if not np.isfinite(y_arr).all():
        raise ValueError("Training target contains non-finite values.")
    if (y_arr < 0.0).any():
        raise ValueError("Training target contains negative ADR values.")

    model_pool = estimators if estimators is not None else _build_estimators(seed=seed)

    summary_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for model_name in MODEL_ORDER:
        if model_name not in model_pool:
            continue
        base_estimator = model_pool[model_name]
        base_pipeline = Pipeline(
            [
                ("preprocessor", build_exp_0005_preprocessor()),
                ("model", base_estimator),
            ]
        )
        is_xgb = isinstance(base_estimator, XGBRegressor)

        for condition_key, use_log_target in TARGET_CONDITIONS:
            label = _config_label(model_name, condition_key)
            if verbose:
                print(f"Running 5-fold GroupKFold: {label} ...", flush=True)

            fold_metrics: list[dict[str, Any]] = []
            fold_fit_times: list[float] = []
            fold_pred_min: list[float] = []
            fold_pred_max: list[float] = []
            effective_xgb_params: dict[str, Any] | None = None

            t_all0 = time.perf_counter()
            for tr_idx, val_idx in folds:
                y_tr = y_arr[tr_idx]
                y_val_orig = y_arr[val_idx]

                y_fit = transform_target_log1p(y_tr) if use_log_target else y_tr

                fold_pipe = clone(base_pipeline)
                t_fit0 = time.perf_counter()
                fold_pipe.fit(X_train.iloc[tr_idx], y_fit)
                fit_s = time.perf_counter() - t_fit0
                fold_fit_times.append(float(fit_s))

                if is_xgb and effective_xgb_params is None:
                    effective_xgb_params = _extract_effective_xgb_params(
                        fold_pipe.named_steps["model"]
                    )

                raw_pred = np.asarray(fold_pipe.predict(X_train.iloc[val_idx]), dtype=float)
                if use_log_target:
                    y_pred_orig = inverse_transform_target_expm1(raw_pred)
                else:
                    if not np.isfinite(raw_pred).all():
                        raise ValueError("Original-target predictions contain non-finite values.")
                    y_pred_orig = raw_pred

                fold_pred_min.append(float(np.min(y_pred_orig)))
                fold_pred_max.append(float(np.max(y_pred_orig)))
                fold_metrics.append(compute_subset_metrics(y_val_orig, y_pred_orig))
            total_s = time.perf_counter() - t_all0

            agg = _aggregate_subset_folds(fold_metrics)

            summary_row = {
                "model": label,
                "base_model": model_name,
                "target_condition": condition_key,
                "use_log1p_target": use_log_target,
                "cv_rmse_mean": agg["rmse_mean"],
                "cv_rmse_std": agg["rmse_std"],
                "cv_mse_mean": agg["mse_mean"],
                "cv_mse_std": agg["mse_std"],
                "cv_mae_mean": agg["mae_mean"],
                "cv_mae_std": agg["mae_std"],
                "cv_r2_mean": agg["r2_mean"],
                "cv_r2_std": agg["r2_std"],
                "fit_time_mean_s": float(np.mean(fold_fit_times)),
                "total_cv_time_s": float(total_s),
            }
            summary_rows.append(summary_row)

            entry: dict[str, Any] = {
                **summary_row,
                "estimator_class": type(base_estimator).__name__,
                "estimator_params": _json_safe_params(base_estimator.get_params()),
                "fold_assignment_digest": fold_digest,
                "fit_time_definition": (
                    "per-fold Pipeline.fit wall-clock seconds including in-fold preprocessing"
                ),
                "predictions_clipped": False,
                "fold_rmse": agg["fold_rmse"],
                "fold_mse": agg["fold_mse"],
                "fold_mae": agg["fold_mae"],
                "fold_r2": agg["fold_r2"],
                "fold_fit_time_s": fold_fit_times,
                "fold_pred_min_adr": fold_pred_min,
                "fold_pred_max_adr": fold_pred_max,
            }
            if is_xgb and effective_xgb_params is not None:
                entry["effective_hyperparameters"] = effective_xgb_params
            model_records.append(entry)

            if verbose:
                print(
                    f"  Done {label}: RMSE={agg['rmse_mean']:.4f} ± {agg['rmse_std']:.4f}, "
                    f"MSE={agg['mse_mean']:.2f}, MAE={agg['mae_mean']:.4f}, "
                    f"R²={agg['r2_mean']:.4f}, total={total_s:.2f}s",
                    flush=True,
                )

    return pd.DataFrame(summary_rows), model_records


def _pct_delta(new_val: float, ref_val: float) -> float:
    if ref_val == 0.0:
        return 0.0
    return ((new_val - ref_val) / abs(ref_val)) * 100.0


def _compute_comparisons(
    model_records: list[dict[str, Any]],
    journal_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute within-model log1p vs original deltas and verify EXP-0006 reproduction."""
    by_pair = {(r["base_model"], r["target_condition"]): r for r in model_records}
    deltas: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        orig = by_pair.get((model_name, "original_target"))
        logm = by_pair.get((model_name, "log1p_target"))
        if not orig or not logm:
            continue
        fold_rmse_deltas = [
            float(lv - ov) for lv, ov in zip(logm["fold_rmse"], orig["fold_rmse"], strict=True)
        ]
        n_improved_rmse = int(sum(1 for d in fold_rmse_deltas if d < 0.0))
        fold_mae_deltas = [
            float(lv - ov) for lv, ov in zip(logm["fold_mae"], orig["fold_mae"], strict=True)
        ]
        n_improved_mae = int(sum(1 for d in fold_mae_deltas if d < 0.0))
        deltas[model_name] = {
            "delta_rmse": float(logm["cv_rmse_mean"] - orig["cv_rmse_mean"]),
            "pct_delta_rmse": float(_pct_delta(logm["cv_rmse_mean"], orig["cv_rmse_mean"])),
            "delta_mse": float(logm["cv_mse_mean"] - orig["cv_mse_mean"]),
            "pct_delta_mse": float(_pct_delta(logm["cv_mse_mean"], orig["cv_mse_mean"])),
            "delta_mae": float(logm["cv_mae_mean"] - orig["cv_mae_mean"]),
            "pct_delta_mae": float(_pct_delta(logm["cv_mae_mean"], orig["cv_mae_mean"])),
            "delta_r2": float(logm["cv_r2_mean"] - orig["cv_r2_mean"]),
            "fold_rmse_deltas": fold_rmse_deltas,
            "n_folds_improved_rmse": n_improved_rmse,
            "fold_mae_deltas": fold_mae_deltas,
            "n_folds_improved_mae": n_improved_mae,
            "n_folds_total": len(fold_rmse_deltas),
        }

    exp06_check: dict[str, dict[str, Any]] = {}
    exp06_path = Path(journal_dir) / EXPERIMENTS_SUBDIR / "EXP-0006.json"
    if exp06_path.is_file():
        data06 = json.loads(exp06_path.read_text(encoding="utf-8"))
        by_name06 = {m["model"]: m for m in data06.get("models", [])}
        for model_name in MODEL_ORDER:
            orig = by_pair.get((model_name, "original_target"))
            ref06 = by_name06.get(f"{model_name} (V1 + Derived)")
            if orig and ref06:
                max_fold_diff = float(
                    np.max(
                        np.abs(
                            np.asarray(orig["fold_rmse"], dtype=float)
                            - np.asarray(ref06["fold_rmse"], dtype=float)
                        )
                    )
                )
                exp06_check[model_name] = {
                    "exp_0006_rmse_mean": float(ref06["cv_rmse_mean"]),
                    "exp_0008_original_rmse_mean": float(orig["cv_rmse_mean"]),
                    "max_abs_fold_rmse_diff": max_fold_diff,
                    "reproduces_exp_0006": bool(max_fold_diff < 1e-9),
                }

    return deltas, exp06_check


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0008_markdown(
    model_records: list[dict[str, Any]],
    deltas: dict[str, dict[str, Any]],
    exp06_check: dict[str, dict[str, Any]],
    fold_verification: dict[str, Any],
    *,
    n_train: int,
    n_train_zero_adr: int,
    n_test: int,
    seed: int,
) -> str:
    """Format EXP-0008 comparison report in Markdown."""
    digest = fold_verification["fold_assignment_digest"]
    lines = [
        "# EXP-0008 — ADR Target Log Transformation (`log1p` / `expm1`) Sensitivity",
        "",
        f"- **Target:** `{TARGET}` (all metrics computed on original ADR units; MSE in ADR²)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `ADR==0={n_train_zero_adr}` "
        f"retained, `test={n_test}` untouched, seed=`{seed}`)",
        "- **Validation protocol:** Exact EXP-0006 5-fold `GroupKFold(n_splits=5, shuffle=True, "
        f"random_state={seed})` (digest `{digest}`, zero group overlap)",
        "- **Target transform rule:** Under `log1p_target`, only training fold targets are "
        "transformed via `np.log1p(y_train)`; validation predictions are inverse-transformed via "
        "`np.expm1(y_pred_log)` without clipping before scoring against original `y_val`.",
        "",
        "## Cross-Validation Metrics (Original ADR Scale)",
        "",
        "| Model | Target Condition | RMSE (mean ± std) | MSE (mean ± std) | "
        "MAE (mean ± std) | R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in model_records:
        lines.append(
            f"| {rec['base_model']} | `{rec['target_condition']}` | "
            f"{rec['cv_rmse_mean']:.4f} ± {rec['cv_rmse_std']:.4f} | "
            f"{rec['cv_mse_mean']:.2f} ± {rec['cv_mse_std']:.2f} | "
            f"{rec['cv_mae_mean']:.4f} ± {rec['cv_mae_std']:.4f} | "
            f"{rec['cv_r2_mean']:.4f} ± {rec['cv_r2_std']:.4f} | "
            f"{rec['fit_time_mean_s']:.2f} | {rec['total_cv_time_s']:.2f} |"
        )

    lines.extend(["", "## Delta (`log1p_target` − `original_target`)", ""])
    for model_name in MODEL_ORDER:
        d = deltas.get(model_name)
        if not d:
            continue
        f_str = ", ".join(f"{v:+.4f}" for v in d["fold_rmse_deltas"])
        lines.append(
            f"- **{model_name}:** "
            f"ΔRMSE `{d['delta_rmse']:+.4f}` (`{d['pct_delta_rmse']:+.2f}%`), "
            f"ΔMSE `{d['delta_mse']:+.2f}` (`{d['pct_delta_mse']:+.2f}%`), "
            f"ΔMAE `{d['delta_mae']:+.4f}` (`{d['pct_delta_mae']:+.2f}%`), "
            f"ΔR² `{d['delta_r2']:+.4f}` | "
            f"RMSE folds improved: `{d['n_folds_improved_rmse']}/{d['n_folds_total']}` "
            f"(`[{f_str}]`), "
            f"MAE folds improved: `{d['n_folds_improved_mae']}/{d['n_folds_total']}`"
        )

    if exp06_check:
        lines.extend(["", "## EXP-0006 Original-Target Reproduction Check", ""])
        for model_name, chk in exp06_check.items():
            lines.append(
                f"- **{model_name}:** EXP-0006 RMSE `{chk['exp_0006_rmse_mean']:.4f}` vs. "
                f"EXP-0008 original RMSE `{chk['exp_0008_original_rmse_mean']:.4f}` "
                f"(max fold diff `{chk['max_abs_fold_rmse_diff']:.2e}`, "
                f"reproduced=`{chk['reproduces_exp_0006']}`)"
            )
    lines.append("")
    return "\n".join(lines)


def _build_reasoning(deltas: dict[str, dict[str, Any]]) -> str:
    parts: list[str] = []
    for model_name in MODEL_ORDER:
        d = deltas.get(model_name)
        if not d:
            continue
        parts.append(
            f"{model_name} (log1p - original): "
            f"ΔRMSE={d['delta_rmse']:+.4f} ({d['pct_delta_rmse']:+.2f}%, "
            f"{d['n_folds_improved_rmse']}/{d['n_folds_total']} folds improved), "
            f"ΔMAE={d['delta_mae']:+.4f} ({d['pct_delta_mae']:+.2f}%), "
            f"ΔMSE={d['delta_mse']:+.2f}, ΔR²={d['delta_r2']:+.4f}"
        )
    return (
        "5-fold GroupKFold target log1p/expm1 sensitivity completed on original ADR scale "
        "(ADR == 0 rows retained, predictions unclipped): "
        + "; ".join(parts)
        + ". Marked 'completed' pending review; held-out test set untouched."
    )


def run_exp_0008(
    *,
    data_path: Path = CLEANED_PATH,
    split_path: Path | None = None,
    output_dir: Path = DEFAULT_EXP_OUTPUT_DIR,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
    experiment_id: str = EXPERIMENT_ID,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int | None = None,
    estimators: dict[str, Any] | None = None,
    register_in_journal: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute EXP-0008, save isolated outputs, and optionally register in the journal."""
    resolved_seed = default_seed() if seed is None else int(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_split_path = split_path or (DEFAULT_RESULTS_DIR / DEFAULT_SPLIT_FILENAME)

    df = pd.read_csv(data_path)
    X, y = get_xy(df)

    split_info = get_or_create_split(
        y,
        resolved_split_path,
        test_size=test_size,
        seed=resolved_seed,
        dataset_path=Path(data_path),
    )

    # Slice training rows only; held-out test rows are never accessed or evaluated.
    train_indices = split_info["train_indices"]
    X_train = X.iloc[train_indices].copy().reset_index(drop=True)
    y_train = y.iloc[train_indices].copy().reset_index(drop=True)
    n_train_zero_adr = int((y_train.to_numpy(dtype=float) == 0.0).sum())

    folds, _group_ids, fold_verification = build_and_verify_grouped_folds(
        X_train,
        n_splits=cv_folds,
        seed=resolved_seed,
    )

    summary_df, model_records = evaluate_target_log_transform(
        X_train,
        y_train,
        folds=folds,
        fold_digest=fold_verification["fold_assignment_digest"],
        seed=resolved_seed,
        estimators=estimators,
        verbose=verbose,
    )

    deltas, exp06_check = _compute_comparisons(model_records, Path(journal_dir))

    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    summary_df.to_csv(csv_path, index=False)
    markdown = format_exp_0008_markdown(
        model_records,
        deltas,
        exp06_check,
        fold_verification,
        n_train=split_info["n_train"],
        n_train_zero_adr=n_train_zero_adr,
        n_test=split_info["n_test"],
        seed=resolved_seed,
    )
    md_path.write_text(markdown, encoding="utf-8")

    timestamp = datetime.now().isoformat(timespec="seconds")
    repro = capture_reproducibility_context(
        dataset_path=Path(data_path),
        split_path=resolved_split_path,
        include_environment=True,
    )
    if isinstance(repro.get("package_versions"), dict):
        repro["package_versions"]["xgboost"] = xgboost.__version__

    record = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "recorded_at": timestamp,
        "provenance": "recorded_automatically",
        "stage": "preprocessing",
        "status": "completed",
        "hypothesis": (
            "Training tree models on log1p(ADR) and inverse-transforming predictions via expm1 "
            "may reduce typical absolute error (MAE) by stabilizing right-skewed variance, while "
            "potentially trading off original-scale RMSE due to Jensen's inequality and the "
            "gap between log1p(0)=0 and paid ADR rates."
        ),
        "changes": [
            "Compared original ADR target vs. training-only log1p(ADR) target with expm1 "
            "inverse transformation (unclipped) prior to original-scale metric evaluation.",
            "Evaluated XGBRegressor and RandomForestRegressor with V1 + Derived features "
            "(TotalNights, TotalGuests) on the exact EXP-0006 5-fold GroupKFold splits.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (all evaluation metrics on original ADR units; MSE in ADR²).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 rows; ADR == 0 rows retained).",
            f"Split: Locked 80/20 split (train={split_info['n_train']}, "
            f"train ADR==0={n_train_zero_adr}, test={split_info['n_test']} untouched, seed=42).",
            "Validation: Identical EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, "
            "random_state=42) grouped by exact 19 V1 features.",
            "Preprocessing fitted strictly inside each fold; no hyperparameter tuning.",
        ],
        "preprocessing_settings": {
            "version": "v1_plus_derived_totals_target_log1p_comparison",
            "v1_module": "models/shared/preprocessing/regression.py",
            "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py",
            "defaults": {"scale_numeric": False, "min_frequency": 10},
            "derived_features": ["TotalNights", "TotalGuests"],
            "target_transform": {
                "forward": "numpy.log1p (applied strictly to training fold target)",
                "inverse": "numpy.expm1 (applied to validation predictions before scoring)",
                "validation_checks": "finite and >= 0 before log1p; finite after expm1",
                "prediction_clipping": False,
                "zero_adr_rows_retained": True,
            },
            "n_input_features": len(FEATURES),
            "features": list(FEATURES),
        },
        "split_metadata": {
            "created_at": split_info.get("created_at"),
            "n_rows": split_info["n_rows"],
            "n_train": split_info["n_train"],
            "n_train_zero_adr": n_train_zero_adr,
            "n_test": split_info["n_test"],
            "test_size": split_info["test_size"],
            "random_state": split_info["random_state"],
            "stratify": split_info["stratify"],
        },
        "cv_protocol": {
            "splitter": "GroupKFold",
            "n_splits": cv_folds,
            "shuffle": True,
            "random_state": resolved_seed,
            "preprocessing_fitted_inside_fold": True,
            "hyperparameter_tuning": False,
            "test_set_evaluated": False,
            "fold_verification": fold_verification,
        },
        "target_transform_deltas_log1p_minus_original": deltas,
        "exp_0006_reproduction_check": exp06_check,
        "reproducibility": repro,
        "models": model_records,
        "error": None,
        "decision": "Completed; pending human review before accepting or rejecting",
        "reasoning": _build_reasoning(deltas),
        "artifacts": {
            "split_json": _to_repo_relative(resolved_split_path),
            "results_csv": _to_repo_relative(csv_path),
            "results_json": _to_repo_relative(json_path),
            "comparison_md": _to_repo_relative(md_path),
        },
    }
    json_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    journal_paths: dict[str, Path] | None = None
    if register_in_journal:
        journal_paths = register_experiment(record, journal_dir=journal_dir)

    return {
        "record": record,
        "summary_df": summary_df,
        "deltas": deltas,
        "exp06_check": exp06_check,
        "output_paths": {
            "results_csv": csv_path,
            "results_json": json_path,
            "comparison_md": md_path,
        },
        "journal_paths": journal_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EXP-0008 (ADR target log1p/expm1 sensitivity under 5-fold GroupKFold)."
    )
    parser.add_argument("--data", type=Path, default=CLEANED_PATH)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXP_OUTPUT_DIR)
    parser.add_argument("--journal-dir", type=Path, default=DEFAULT_JOURNAL_DIR)
    parser.add_argument("--seed", type=int, default=default_seed())
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument(
        "--no-journal",
        action="store_true",
        help="Run and save outputs without registering in docs/regression_journal.",
    )
    args = parser.parse_args(argv)

    result = run_exp_0008(
        data_path=args.data,
        split_path=args.split_path,
        output_dir=args.output_dir,
        journal_dir=args.journal_dir,
        cv_folds=args.cv_folds,
        seed=args.seed,
        register_in_journal=not args.no_journal,
        verbose=True,
    )
    print()
    print(result["output_paths"]["comparison_md"].read_text(encoding="utf-8"))
    for label, path in result["output_paths"].items():
        print(f"[{label}] {path}")
    if result["journal_paths"]:
        for label, path in result["journal_paths"].items():
            print(f"[journal:{label}] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
