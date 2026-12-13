"""EXP-0009: Arrival-date calendar feature sensitivity under 5-fold GroupKFold.

Tests whether adding three legitimate booking-time calendar features derived
from ``date`` in ``H2_cleaned.csv`` improves ``XGBRegressor`` and
``RandomForestRegressor`` (both with V1 + ``TotalNights`` / ``TotalGuests``):
- ``ArrivalDateWeekNumber`` (SQL Server DATEPART(wk) formula: 100% match to raw H2.csv)
- ``ArrivalDateDayOfMonth`` (1..31)
- ``ArrivalDayOfWeek`` (Monday..Sunday, one-hot encoded)

Uses the exact EXP-0006 5-fold ``GroupKFold`` splits (grouped strictly by the
19 approved V1 features, digest ``939b68677866cd41``) without modifying V1
preprocessing or evaluating the held-out test set.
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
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

EXPERIMENT_ID = "EXP-0009"
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0009"
EXP_CSV_FILENAME = "exp_0009_cv_results.csv"
EXP_JSON_FILENAME = "exp_0009_cv_results.json"
EXP_MD_FILENAME = "exp_0009_comparison.md"

MODEL_ORDER = ("XGBRegressor", "RandomForestRegressor")
CALENDAR_VARIANTS: tuple[tuple[str, bool], ...] = (
    ("V1 + Derived", False),
    ("V1 + Derived + Calendar", True),
)
CALENDAR_NUMERIC_NAMES = ("ArrivalDateWeekNumber", "ArrivalDateDayOfMonth")
CALENDAR_CATEGORICAL_NAMES = ("ArrivalDayOfWeek",)


def _parse_arrival_dates(date_input: pd.DataFrame | pd.Series) -> pd.Series:
    """Strictly parse YYYY-MM-DD arrival dates, rejecting missing or malformed values."""
    if isinstance(date_input, pd.DataFrame):
        if "date" not in date_input.columns:
            raise ValueError("Column 'date' is missing; cannot derive calendar features.")
        series = date_input["date"]
    else:
        series = date_input

    if pd.api.types.is_datetime64_any_dtype(series):
        dates = series
    else:
        dates = pd.to_datetime(series, format="%Y-%m-%d", errors="raise")

    if dates.isna().any():
        raise ValueError(f"'date' has {int(dates.isna().sum())} missing values.")
    return dates


def derive_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive ArrivalDateWeekNumber, ArrivalDateDayOfMonth, and ArrivalDayOfWeek from date.

    ``ArrivalDateWeekNumber`` uses the SQL Server ``DATEPART(wk, date)`` rule
    (Sunday-starting week 1 containing Jan 1), verified as a 100.0% match to the
    original ``ArrivalDateWeekNumber`` column across all 79,330 rows of H2.csv.
    """
    dates = _parse_arrival_dates(df)
    jan1 = pd.to_datetime(dates.dt.year.astype(str) + "-01-01", format="%Y-%m-%d")
    jan1_is_sunday = jan1.dt.day_of_week == 6
    week_num = dates.dt.strftime("%U").astype(int) + (~jan1_is_sunday).astype(int)

    return pd.DataFrame(
        {
            "ArrivalDateWeekNumber": week_num.to_numpy(dtype=int),
            "ArrivalDateDayOfMonth": dates.dt.day.to_numpy(dtype=int),
            "ArrivalDayOfWeek": dates.dt.day_name().astype("string").to_numpy(),
        },
        index=df.index,
    )


def _extract_calendar_numeric(date_frame: pd.DataFrame) -> np.ndarray:
    cal = derive_calendar_features(date_frame)
    return cal[list(CALENDAR_NUMERIC_NAMES)].to_numpy(dtype=float)


def _calendar_numeric_names_out(
    transformer: FunctionTransformer, input_features: Any
) -> np.ndarray:
    del transformer, input_features
    return np.asarray(CALENDAR_NUMERIC_NAMES, dtype=object)


def _extract_day_of_week(date_frame: pd.DataFrame) -> pd.DataFrame:
    cal = derive_calendar_features(date_frame)
    return cal[list(CALENDAR_CATEGORICAL_NAMES)]


def _day_of_week_names_out(
    transformer: FunctionTransformer, input_features: Any
) -> np.ndarray:
    del transformer, input_features
    return np.asarray(CALENDAR_CATEGORICAL_NAMES, dtype=object)


def build_exp_0009_preprocessor() -> ColumnTransformer:
    """Build isolated EXP-0009 preprocessor: EXP-0005 (V1+Derived) + 3 calendar features.

    Expects input DataFrame containing the 19 approved V1 ``FEATURES`` plus
    ``date``. Reuses EXP-0005's exact pipeline for the 19 V1 features (preserving
    all 241 columns bit-for-bit) and appends ``ArrivalDateWeekNumber``,
    ``ArrivalDateDayOfMonth`` (numeric), and one-hot ``ArrivalDayOfWeek``.
    """
    cal_num_pipe = Pipeline(
        [
            (
                "extract",
                FunctionTransformer(
                    _extract_calendar_numeric,
                    feature_names_out=_calendar_numeric_names_out,
                ),
            ),
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    cal_dow_pipe = Pipeline(
        [
            (
                "extract",
                FunctionTransformer(
                    _extract_day_of_week,
                    feature_names_out=_day_of_week_names_out,
                ),
            ),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        [
            ("v1_derived", build_exp_0005_preprocessor(), list(FEATURES)),
            ("cal_num", cal_num_pipe, ["date"]),
            ("cal_dow", cal_dow_pipe, ["date"]),
        ]
    )


def prepare_exp_0009_inputs(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Extract aligned V1 features, V1+date calendar input frame, and ADR target."""
    X_v1, y = get_xy(df)
    _parse_arrival_dates(df)  # fail fast on missing/malformed date before CV
    if not X_v1.index.equals(df.index) or not y.index.equals(df.index):
        raise ValueError("Row index alignment mismatch between df, X_v1, and y.")
    X_with_date = X_v1.copy()
    X_with_date["date"] = df["date"].to_numpy()
    return X_v1, X_with_date, y


def _config_label(model_name: str, variant_tag: str) -> str:
    return f"{model_name} ({variant_tag})"


def _build_estimators(seed: int) -> dict[str, Any]:
    baselines = build_baseline_models(seed=seed)
    return {
        "XGBRegressor": build_xgboost_baseline(seed=seed),
        "RandomForestRegressor": baselines["RandomForestRegressor"],
    }


def evaluate_calendar_features(
    X_v1_train: pd.DataFrame,
    X_cal_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fold_digest: str,
    seed: int = 42,
    estimators: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compare V1+Derived vs V1+Derived+Calendar on identical GroupKFold splits."""
    if not X_v1_train.index.equals(X_cal_train.index) or not X_v1_train.index.equals(y_train.index):
        raise ValueError("Training frames and target do not share identical row indices.")

    y_arr = y_train.to_numpy(dtype=float)
    model_pool = estimators if estimators is not None else _build_estimators(seed=seed)

    summary_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for model_name in MODEL_ORDER:
        if model_name not in model_pool:
            continue
        base_estimator = model_pool[model_name]
        is_xgb = isinstance(base_estimator, XGBRegressor)

        for variant_tag, use_calendar in CALENDAR_VARIANTS:
            label = _config_label(model_name, variant_tag)
            if verbose:
                print(f"Running 5-fold GroupKFold: {label} ...", flush=True)

            X_use = X_cal_train if use_calendar else X_v1_train
            preprocessor = (
                build_exp_0009_preprocessor() if use_calendar else build_exp_0005_preprocessor()
            )
            base_pipeline = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("model", base_estimator),
                ]
            )

            fold_metrics: list[dict[str, Any]] = []
            fold_fit_times: list[float] = []
            effective_xgb_params: dict[str, Any] | None = None

            t_all0 = time.perf_counter()
            for tr_idx, val_idx in folds:
                fold_pipe = clone(base_pipeline)
                t_fit0 = time.perf_counter()
                fold_pipe.fit(X_use.iloc[tr_idx], y_train.iloc[tr_idx])
                fit_s = time.perf_counter() - t_fit0
                fold_fit_times.append(float(fit_s))

                if is_xgb and effective_xgb_params is None:
                    effective_xgb_params = _extract_effective_xgb_params(
                        fold_pipe.named_steps["model"]
                    )

                y_pred = np.asarray(fold_pipe.predict(X_use.iloc[val_idx]), dtype=float)
                fold_metrics.append(compute_subset_metrics(y_arr[val_idx], y_pred))
            total_s = time.perf_counter() - t_all0

            agg = _aggregate_subset_folds(fold_metrics)
            summary_row = {
                "model": label,
                "base_model": model_name,
                "with_calendar_features": use_calendar,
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
                "fold_rmse": agg["fold_rmse"],
                "fold_mse": agg["fold_mse"],
                "fold_mae": agg["fold_mae"],
                "fold_r2": agg["fold_r2"],
                "fold_fit_time_s": fold_fit_times,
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
    """Compute within-model calendar deltas and verify EXP-0006 baseline reproduction."""
    by_pair = {(r["base_model"], r["with_calendar_features"]): r for r in model_records}
    deltas: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        base = by_pair.get((model_name, False))
        cal = by_pair.get((model_name, True))
        if not base or not cal:
            continue
        fold_rmse_deltas = [
            float(cv - bv) for cv, bv in zip(cal["fold_rmse"], base["fold_rmse"], strict=True)
        ]
        fold_mae_deltas = [
            float(cv - bv) for cv, bv in zip(cal["fold_mae"], base["fold_mae"], strict=True)
        ]
        deltas[model_name] = {
            "delta_rmse": float(cal["cv_rmse_mean"] - base["cv_rmse_mean"]),
            "pct_delta_rmse": float(_pct_delta(cal["cv_rmse_mean"], base["cv_rmse_mean"])),
            "delta_mse": float(cal["cv_mse_mean"] - base["cv_mse_mean"]),
            "pct_delta_mse": float(_pct_delta(cal["cv_mse_mean"], base["cv_mse_mean"])),
            "delta_mae": float(cal["cv_mae_mean"] - base["cv_mae_mean"]),
            "pct_delta_mae": float(_pct_delta(cal["cv_mae_mean"], base["cv_mae_mean"])),
            "delta_r2": float(cal["cv_r2_mean"] - base["cv_r2_mean"]),
            "fold_rmse_deltas": fold_rmse_deltas,
            "n_folds_improved_rmse": int(sum(1 for d in fold_rmse_deltas if d < 0.0)),
            "fold_mae_deltas": fold_mae_deltas,
            "n_folds_improved_mae": int(sum(1 for d in fold_mae_deltas if d < 0.0)),
            "n_folds_total": len(fold_rmse_deltas),
        }

    exp06_check: dict[str, dict[str, Any]] = {}
    exp06_path = Path(journal_dir) / EXPERIMENTS_SUBDIR / "EXP-0006.json"
    if exp06_path.is_file():
        data06 = json.loads(exp06_path.read_text(encoding="utf-8"))
        by_name06 = {m["model"]: m for m in data06.get("models", [])}
        for model_name in MODEL_ORDER:
            base = by_pair.get((model_name, False))
            ref06 = by_name06.get(f"{model_name} (V1 + Derived)")
            if base and ref06:
                max_fold_diff = float(
                    np.max(
                        np.abs(
                            np.asarray(base["fold_rmse"], dtype=float)
                            - np.asarray(ref06["fold_rmse"], dtype=float)
                        )
                    )
                )
                exp06_check[model_name] = {
                    "exp_0006_rmse_mean": float(ref06["cv_rmse_mean"]),
                    "exp_0009_baseline_rmse_mean": float(base["cv_rmse_mean"]),
                    "max_abs_fold_rmse_diff": max_fold_diff,
                    "reproduces_exp_0006": bool(max_fold_diff < 1e-9),
                }

    return deltas, exp06_check


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0009_markdown(
    model_records: list[dict[str, Any]],
    deltas: dict[str, dict[str, Any]],
    exp06_check: dict[str, dict[str, Any]],
    fold_verification: dict[str, Any],
    *,
    n_train: int,
    n_test: int,
    seed: int,
) -> str:
    """Format EXP-0009 calendar-feature sensitivity results as Markdown."""
    digest = fold_verification["fold_assignment_digest"]
    lines = [
        "# EXP-0009 — Arrival-Date Calendar Feature Sensitivity (5-Fold `GroupKFold`)",
        "",
        f"- **Target:** `{TARGET}` (original ADR units; MSE in ADR²; `ADR == 0` rows retained)",
        "- **Calendar features added (from `date`):** "
        "`ArrivalDateWeekNumber` (SQL Server `DATEPART(wk)` 1..53, 100% match to raw H2.csv), "
        "`ArrivalDateDayOfMonth` (1..31), `ArrivalDayOfWeek` (`Monday`..`Sunday`, one-hot encoded)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}` untouched, "
        f"seed=`{seed}`)",
        "- **Validation protocol:** Exact EXP-0006 5-fold `GroupKFold(n_splits=5, shuffle=True, "
        f"random_state={seed})` grouped strictly on the 19 V1 features (digest `{digest}`, "
        "zero group overlap; group keys NOT redefined)",
        "",
        "## Cross-Validation Metrics (Training Split Only)",
        "",
        "| Model | Feature Set | RMSE (mean ± std) | MSE (mean ± std) | "
        "MAE (mean ± std) | R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in model_records:
        tag = "V1 + Derived + Calendar" if rec["with_calendar_features"] else "V1 + Derived"
        lines.append(
            f"| {rec['base_model']} | `{tag}` | "
            f"{rec['cv_rmse_mean']:.4f} ± {rec['cv_rmse_std']:.4f} | "
            f"{rec['cv_mse_mean']:.2f} ± {rec['cv_mse_std']:.2f} | "
            f"{rec['cv_mae_mean']:.4f} ± {rec['cv_mae_std']:.4f} | "
            f"{rec['cv_r2_mean']:.4f} ± {rec['cv_r2_std']:.4f} | "
            f"{rec['fit_time_mean_s']:.2f} | {rec['total_cv_time_s']:.2f} |"
        )

    lines.extend(["", "## Delta (`V1 + Derived + Calendar` − `V1 + Derived`)", ""])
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
        lines.extend(["", "## EXP-0006 Baseline Reproduction Check", ""])
        for model_name, chk in exp06_check.items():
            lines.append(
                f"- **{model_name}:** EXP-0006 RMSE `{chk['exp_0006_rmse_mean']:.4f}` vs. "
                f"EXP-0009 baseline RMSE `{chk['exp_0009_baseline_rmse_mean']:.4f}` "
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
            f"{model_name} (+Calendar - Baseline): "
            f"ΔRMSE={d['delta_rmse']:+.4f} ({d['pct_delta_rmse']:+.2f}%, "
            f"{d['n_folds_improved_rmse']}/{d['n_folds_total']} folds improved), "
            f"ΔMAE={d['delta_mae']:+.4f} ({d['pct_delta_mae']:+.2f}%), "
            f"ΔMSE={d['delta_mse']:+.2f}, ΔR²={d['delta_r2']:+.4f}"
        )
    return (
        "5-fold GroupKFold calendar-feature sensitivity completed on fixed EXP-0006 folds "
        "(ArrivalDateWeekNumber, ArrivalDateDayOfMonth, ArrivalDayOfWeek): "
        + "; ".join(parts)
        + ". Marked 'completed' pending review; held-out test set untouched."
    )


def run_exp_0009(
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
    """Execute EXP-0009, save isolated outputs, and optionally register in the journal."""
    resolved_seed = default_seed() if seed is None else int(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_split_path = split_path or (DEFAULT_RESULTS_DIR / DEFAULT_SPLIT_FILENAME)

    df = pd.read_csv(data_path)
    X_v1, X_with_date, y = prepare_exp_0009_inputs(df)

    split_info = get_or_create_split(
        y,
        resolved_split_path,
        test_size=test_size,
        seed=resolved_seed,
        dataset_path=Path(data_path),
    )

    # Slice training rows only; held-out test rows are never accessed or evaluated.
    train_indices = split_info["train_indices"]
    X_v1_train = X_v1.iloc[train_indices].copy().reset_index(drop=True)
    X_cal_train = X_with_date.iloc[train_indices].copy().reset_index(drop=True)
    y_train = y.iloc[train_indices].copy().reset_index(drop=True)

    # Group strictly by the 19 approved V1 features (exact EXP-0006 folds).
    folds, _group_ids, fold_verification = build_and_verify_grouped_folds(
        X_v1_train,
        n_splits=cv_folds,
        seed=resolved_seed,
    )

    summary_df, model_records = evaluate_calendar_features(
        X_v1_train,
        X_cal_train,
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
    markdown = format_exp_0009_markdown(
        model_records,
        deltas,
        exp06_check,
        fold_verification,
        n_train=split_info["n_train"],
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
            "Adding booking-time calendar features derived from arrival date "
            "(ArrivalDateWeekNumber, ArrivalDateDayOfMonth, ArrivalDayOfWeek) will capture "
            "intra-month seasonality and day-of-week pricing patterns, improving CV RMSE and MAE "
            "for XGBRegressor and RandomForestRegressor on fixed EXP-0006 grouped folds."
        ),
        "changes": [
            "Added isolated EXP-0009 preprocessor extending EXP-0005 "
            "(V1 + TotalNights/TotalGuests) with ArrivalDateWeekNumber "
            "(SQL Server DATEPART(wk) formula, 100% match to raw H2.csv), "
            "ArrivalDateDayOfMonth (1..31), and one-hot ArrivalDayOfWeek (Monday..Sunday).",
            "Compared V1 + Derived vs. V1 + Derived + Calendar for XGBRegressor and "
            "RandomForestRegressor on the exact fixed EXP-0006 5-fold GroupKFold splits.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units; MSE in ADR²; ADR == 0 rows retained).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 rows; unmodified).",
            f"Split: Locked 80/20 split (train={split_info['n_train']}, "
            f"test={split_info['n_test']} untouched, seed=42).",
            "Validation: Exact EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, "
            "random_state=42) grouped strictly by the 19 V1 features (groups not redefined).",
            "Shared models/shared/preprocessing/regression.py unmodified; "
            "no hyperparameter tuning.",
        ],
        "preprocessing_settings": {
            "version": "v1_plus_derived_totals_plus_calendar",
            "base_version": "v1_plus_derived_totals",
            "v1_module": "models/shared/preprocessing/regression.py",
            "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py",
            "calendar_module": "src/hotel_booking/regression/exp_0009_calendar_features.py",
            "defaults": {"scale_numeric": False, "min_frequency": 10},
            "derived_features": ["TotalNights", "TotalGuests"],
            "calendar_features_added": {
                "cal_num__ArrivalDateWeekNumber": (
                    "SQL Server DATEPART(wk, date): strftime('%U') + (0 if Jan 1 is Sun else 1), "
                    "verified 100.0% match to raw H2.csv ArrivalDateWeekNumber"
                ),
                "cal_num__ArrivalDateDayOfMonth": "date.dt.day (1..31)",
                "cal_dow__ArrivalDayOfWeek": "date.dt.day_name() one-hot encoded (7 days)",
            },
            "n_input_features": len(FEATURES),
            "features": list(FEATURES),
        },
        "split_metadata": {
            "created_at": split_info.get("created_at"),
            "n_rows": split_info["n_rows"],
            "n_train": split_info["n_train"],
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
        "calendar_deltas_vs_v1_derived": deltas,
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
        description="Run EXP-0009 (arrival-date calendar features under 5-fold GroupKFold)."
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

    result = run_exp_0009(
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
