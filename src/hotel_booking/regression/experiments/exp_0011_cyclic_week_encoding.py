"""EXP-0011: Controlled cyclic week encoding experiment under 5-fold GroupKFold.

Evaluates whether sine/cosine cyclic encoding of ``ArrivalDateWeekNumber``
improves hotel ADR regression performance across ``XGBRegressor``,
``CatBoostRegressor``, and ``RandomForestRegressor`` under three controlled
conditions on the exact locked EXP-0006 5-fold ``GroupKFold`` splits
(fold digest ``939b68677866cd41``):

- **Condition A (Existing baseline):** Established 24 logical features from
  EXP-0010 (19 V1 + ``TotalNights`` + ``TotalGuests`` + ``ArrivalDateWeekNumber``
  + ``ArrivalDateDayOfMonth`` + ``ArrivalDayOfWeek``); raw week only.
- **Condition B (Replace raw week):** Remove ``ArrivalDateWeekNumber`` and add
  ``ArrivalWeekSin`` and ``ArrivalWeekCos`` (25 logical features).
- **Condition C (Add cyclic alongside raw week):** Keep all 24 baseline features
  and add ``ArrivalWeekSin`` and ``ArrivalWeekCos`` (26 logical features).

Period & week-53 convention:
Under the dataset's verified SQL Server ``DATEPART(wk, date)`` rule (100.0%
match to raw ``H2.csv``), every Gregorian year spans weeks ``1..53`` (740
training rows fall in week 53 across 2015–2016). Using period ``P = 53`` with
0-based phase ``theta = 2 * pi * (week - 1) / 53`` maps every week ``1..53``
to a distinct point on the unit circle with smooth wrap-around (week 53 sits one
step before week 1 without colliding onto week 1 as a naive ``P = 52`` formula
would).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import catboost
import numpy as np
import pandas as pd
import xgboost
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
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
    DERIVED_FEATURE_NAMES,
    DERIVED_SOURCE_COLUMNS,
    build_exp_0005_preprocessor,
)
from hotel_booking.regression.experiments.exp_0006_grouped_cv import (  # noqa: E402
    build_and_verify_grouped_folds,
)
from hotel_booking.regression.experiments.exp_0007_adr_zero_sensitivity import (  # noqa: E402
    _aggregate_subset_folds,
    compute_subset_metrics,
)
from hotel_booking.regression.experiments.exp_0009_calendar_features import (  # noqa: E402
    _day_of_week_names_out,
    _extract_day_of_week,
    build_exp_0009_preprocessor,
    derive_calendar_features,
    prepare_exp_0009_inputs,
)
from hotel_booking.regression.experiments.exp_0010_model_comparison import (  # noqa: E402
    EXPECTED_FOLD_DIGEST,
    TABULAR_CATEGORICAL_COLUMNS,
    CatBoostTabularPreprocessor,
    _clone_fold_pipeline,
    _extract_effective_catboost_params,
    _extract_raw_tabular_frame,
    build_catboost_baseline,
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
    NUMERIC_FEATURES,
    TARGET,
)

EXPERIMENT_ID = "EXP-0011"
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0011"
EXP_CSV_FILENAME = "exp_0011_cv_results.csv"
EXP_JSON_FILENAME = "exp_0011_cv_results.json"
EXP_MD_FILENAME = "exp_0011_comparison.md"

WEEK_CYCLE_PERIOD = 53
CYCLIC_WEEK_NAMES: tuple[str, str] = ("ArrivalWeekSin", "ArrivalWeekCos")

CONDITION_A = "A_baseline_raw_week"
CONDITION_B = "B_cyclic_replace_week"
CONDITION_C = "C_cyclic_plus_raw_week"
CONDITION_ORDER: tuple[str, ...] = (CONDITION_A, CONDITION_B, CONDITION_C)
CONDITION_DISPLAY: dict[str, str] = {
    CONDITION_A: "A: Baseline (Raw Week)",
    CONDITION_B: "B: Cyclic Only (No Raw Week)",
    CONDITION_C: "C: Raw Week + Cyclic",
}
CONDITION_CALENDAR_NUMERIC_COLS: dict[str, tuple[str, ...]] = {
    CONDITION_A: ("ArrivalDateWeekNumber", "ArrivalDateDayOfMonth"),
    CONDITION_B: ("ArrivalDateDayOfMonth", "ArrivalWeekSin", "ArrivalWeekCos"),
    CONDITION_C: (
        "ArrivalDateWeekNumber",
        "ArrivalDateDayOfMonth",
        "ArrivalWeekSin",
        "ArrivalWeekCos",
    ),
}

# Run fastest model first for rapid verification, then CatBoost, then Random Forest.
MODEL_ORDER: tuple[str, ...] = (
    "XGBRegressor",
    "CatBoostRegressor",
    "RandomForestRegressor",
)


def compute_cyclic_week_features(
    week_numbers: pd.Series | np.ndarray | list[int],
    *,
    period: int = WEEK_CYCLE_PERIOD,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute deterministic (ArrivalWeekSin, ArrivalWeekCos) for weeks in 1..period.

    Formula:
        theta = 2 * pi * (week - 1) / period
        ArrivalWeekSin = sin(theta)
        ArrivalWeekCos = cos(theta)

    With ``period = 53`` (matching SQL Server ``DATEPART(wk, date)`` where every
    year spans weeks 1..53), week 1 maps to ``(0.0, 1.0)`` and week 53 sits
    one step (``-2*pi/53`` rad) before week 1 with zero collision onto week 1.
    """
    if period <= 0:
        raise ValueError(f"Period must be positive, got {period}.")
    weeks = np.asarray(week_numbers, dtype=float)
    if not np.isfinite(weeks).all():
        n_bad = int((~np.isfinite(weeks)).sum())
        raise ValueError(f"ArrivalDateWeekNumber contains {n_bad} non-finite values.")
    if ((weeks % 1.0) != 0.0).any():
        raise ValueError("ArrivalDateWeekNumber must contain whole-number week indices.")
    if (weeks < 1.0).any() or (weeks > float(period)).any():
        raise ValueError(
            f"ArrivalDateWeekNumber values must lie in [1, {period}], "
            f"got [{float(weeks.min()):g}, {float(weeks.max()):g}]."
        )

    theta = 2.0 * np.pi * (weeks - 1.0) / float(period)
    week_sin = np.sin(theta)
    week_cos = np.cos(theta)
    return week_sin.astype(float), week_cos.astype(float)


def derive_calendar_with_cyclic_week(df: pd.DataFrame) -> pd.DataFrame:
    """Derive EXP-0009 calendar features plus ArrivalWeekSin and ArrivalWeekCos."""
    cal = derive_calendar_features(df)
    week_sin, week_cos = compute_cyclic_week_features(cal["ArrivalDateWeekNumber"].to_numpy())
    out = cal.copy()
    out["ArrivalWeekSin"] = week_sin
    out["ArrivalWeekCos"] = week_cos
    return out


def _validate_condition(condition: str) -> None:
    if condition not in CONDITION_CALENDAR_NUMERIC_COLS:
        raise ValueError(
            f"Unknown EXP-0011 condition '{condition}'; expected one of {CONDITION_ORDER}."
        )


def _extract_cal_num_b(date_frame: pd.DataFrame) -> np.ndarray:
    cal = derive_calendar_with_cyclic_week(date_frame)
    return cal[list(CONDITION_CALENDAR_NUMERIC_COLS[CONDITION_B])].to_numpy(dtype=float)


def _cal_num_b_names_out(transformer: FunctionTransformer, input_features: Any) -> np.ndarray:
    del transformer, input_features
    return np.asarray(CONDITION_CALENDAR_NUMERIC_COLS[CONDITION_B], dtype=object)


def _extract_cal_num_c(date_frame: pd.DataFrame) -> np.ndarray:
    cal = derive_calendar_with_cyclic_week(date_frame)
    return cal[list(CONDITION_CALENDAR_NUMERIC_COLS[CONDITION_C])].to_numpy(dtype=float)


def _cal_num_c_names_out(transformer: FunctionTransformer, input_features: Any) -> np.ndarray:
    del transformer, input_features
    return np.asarray(CONDITION_CALENDAR_NUMERIC_COLS[CONDITION_C], dtype=object)


def build_exp_0011_sparse_preprocessor(condition: str) -> ColumnTransformer:
    """Build fold-safe sparse OHE preprocessor for XGBoost & Random Forest.

    Condition A reuses EXP-0009's exact preprocessor unchanged. Conditions B and
    C reuse EXP-0005's exact V1+Derived branch and EXP-0009's exact day-of-week
    OHE branch, varying only the ``cal_num`` numeric calendar columns.
    """
    _validate_condition(condition)
    if condition == CONDITION_A:
        return build_exp_0009_preprocessor()

    if condition == CONDITION_B:
        extract_fn, names_fn = _extract_cal_num_b, _cal_num_b_names_out
    else:
        extract_fn, names_fn = _extract_cal_num_c, _cal_num_c_names_out

    cal_num_pipe = Pipeline(
        [
            ("extract", FunctionTransformer(extract_fn, feature_names_out=names_fn)),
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


class CatBoostCyclicWeekPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-safe tabular preprocessor for CatBoost under Conditions B and C.

    Preserves EXP-0010's exact fold-local median imputation on base numerics,
    post-imputation ``TotalNights`` / ``TotalGuests`` derivation, and native
    plain-string ``object`` categorical handling across all 11 categorical cols.
    """

    def __init__(self, condition: str = CONDITION_C) -> None:
        self.condition = condition

    def _base_numeric_cols(self) -> tuple[str, ...]:
        _validate_condition(self.condition)
        return tuple(NUMERIC_FEATURES) + CONDITION_CALENDAR_NUMERIC_COLS[self.condition]

    def _extract_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        raw_df = _extract_raw_tabular_frame(X)
        week_sin, week_cos = compute_cyclic_week_features(
            raw_df["ArrivalDateWeekNumber"].to_numpy()
        )
        raw_df = raw_df.copy()
        raw_df["ArrivalWeekSin"] = week_sin
        raw_df["ArrivalWeekCos"] = week_cos
        return raw_df

    def fit(self, X: pd.DataFrame, y: Any = None) -> CatBoostCyclicWeekPreprocessor:
        del y
        raw_df = self._extract_frame(X)
        base_cols = self._base_numeric_cols()
        self.num_imputer_ = SimpleImputer(strategy="median")
        self.num_imputer_.fit(raw_df[list(base_cols)].to_numpy(dtype=float))
        self.output_numeric_columns_ = list(base_cols) + list(DERIVED_FEATURE_NAMES)
        self.output_columns_ = self.output_numeric_columns_ + list(TABULAR_CATEGORICAL_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw_df = self._extract_frame(X)
        base_cols = self._base_numeric_cols()
        imputed = self.num_imputer_.transform(raw_df[list(base_cols)].to_numpy(dtype=float))
        num_df = pd.DataFrame(imputed, columns=list(base_cols), index=raw_df.index)
        comp = num_df[list(DERIVED_SOURCE_COLUMNS)].to_numpy(dtype=float)
        num_df["TotalNights"] = comp[:, 0] + comp[:, 1]
        num_df["TotalGuests"] = comp[:, 2] + comp[:, 3] + comp[:, 4]
        num_df = num_df[self.output_numeric_columns_]

        cat_data: dict[str, pd.Series] = {}
        for col in TABULAR_CATEGORICAL_COLUMNS:
            vals = raw_df[col].astype("string").fillna("Unknown").to_list()
            cat_data[col] = pd.Series([str(v) for v in vals], index=raw_df.index, dtype=object)
        cat_df = pd.DataFrame(cat_data, index=raw_df.index)
        return pd.concat([num_df, cat_df], axis=1)[self.output_columns_]


def build_exp_0011_catboost_preprocessor(condition: str) -> BaseEstimator:
    """Return EXP-0010 preprocessor for Condition A, or cyclic variant for B/C."""
    _validate_condition(condition)
    if condition == CONDITION_A:
        return CatBoostTabularPreprocessor()
    return CatBoostCyclicWeekPreprocessor(condition=condition)


def _config_label(model_name: str, condition: str) -> str:
    return f"{model_name} ({CONDITION_DISPLAY[condition]})"


def _build_estimators(seed: int) -> dict[str, Any]:
    baselines = build_baseline_models(seed=seed)
    return {
        "XGBRegressor": build_xgboost_baseline(seed=seed),
        "CatBoostRegressor": build_catboost_baseline(seed=seed),
        "RandomForestRegressor": baselines["RandomForestRegressor"],
    }


def evaluate_cyclic_week_conditions(
    X_cal_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fold_digest: str,
    seed: int = 42,
    estimators: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate Conditions A, B, and C across all three models on identical folds."""
    if not X_cal_train.index.equals(y_train.index):
        raise ValueError("Training features and target do not share identical row indices.")

    y_arr = y_train.to_numpy(dtype=float)
    model_pool = estimators if estimators is not None else _build_estimators(seed=seed)

    summary_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for model_name in MODEL_ORDER:
        if model_name not in model_pool:
            continue
        base_estimator = model_pool[model_name]
        is_xgb = isinstance(base_estimator, XGBRegressor)
        is_cb = isinstance(base_estimator, CatBoostRegressor)

        for condition in CONDITION_ORDER:
            label = _config_label(model_name, condition)
            preprocessor = (
                build_exp_0011_catboost_preprocessor(condition)
                if is_cb
                else build_exp_0011_sparse_preprocessor(condition)
            )
            base_pipeline = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("model", base_estimator),
                ]
            )

            if verbose:
                print(f"Running {len(folds)}-fold GroupKFold: {label} ...", flush=True)

            fold_metrics: list[dict[str, Any]] = []
            fold_fit_times: list[float] = []
            fold_predict_times: list[float] = []
            effective_params: dict[str, Any] | None = None

            t_all0 = time.perf_counter()
            for fold_num, (tr_idx, val_idx) in enumerate(folds, start=1):
                fold_pipe = _clone_fold_pipeline(base_pipeline)
                t_fit0 = time.perf_counter()
                fold_pipe.fit(X_cal_train.iloc[tr_idx], y_train.iloc[tr_idx])
                fit_s = time.perf_counter() - t_fit0
                fold_fit_times.append(float(fit_s))

                if effective_params is None:
                    fitted_est = fold_pipe.named_steps["model"]
                    if is_xgb:
                        effective_params = _extract_effective_xgb_params(fitted_est)
                    elif is_cb:
                        effective_params = _extract_effective_catboost_params(fitted_est)

                t_pred0 = time.perf_counter()
                y_pred = np.asarray(fold_pipe.predict(X_cal_train.iloc[val_idx]), dtype=float)
                pred_s = time.perf_counter() - t_pred0
                fold_predict_times.append(float(pred_s))

                if not np.isfinite(y_pred).all():
                    raise ValueError(f"{label} produced non-finite validation predictions.")
                fm = compute_subset_metrics(y_arr[val_idx], y_pred)
                fold_metrics.append(fm)

                if verbose and (is_cb or model_name == "RandomForestRegressor"):
                    print(
                        f"    fold {fold_num}/{len(folds)}: "
                        f"RMSE={fm['rmse']:.4f}, MAE={fm['mae']:.4f}, fit={fit_s:.1f}s",
                        flush=True,
                    )
            total_s = time.perf_counter() - t_all0

            agg = _aggregate_subset_folds(fold_metrics)
            n_logical = (
                len(NUMERIC_FEATURES)
                + len(DERIVED_FEATURE_NAMES)
                + len(CONDITION_CALENDAR_NUMERIC_COLS[condition])
                + len(TABULAR_CATEGORICAL_COLUMNS)
            )
            summary_row = {
                "model": label,
                "base_model": model_name,
                "condition": condition,
                "condition_label": CONDITION_DISPLAY[condition],
                "n_logical_features": n_logical,
                "cv_rmse_mean": agg["rmse_mean"],
                "cv_rmse_std": agg["rmse_std"],
                "cv_mse_mean": agg["mse_mean"],
                "cv_mse_std": agg["mse_std"],
                "cv_mae_mean": agg["mae_mean"],
                "cv_mae_std": agg["mae_std"],
                "cv_r2_mean": agg["r2_mean"],
                "cv_r2_std": agg["r2_std"],
                "fit_time_mean_s": float(np.mean(fold_fit_times)),
                "predict_time_mean_s": float(np.mean(fold_predict_times)),
                "total_cv_time_s": float(total_s),
            }
            summary_rows.append(summary_row)

            entry: dict[str, Any] = {
                **summary_row,
                "estimator_class": type(base_estimator).__name__,
                "estimator_params": _json_safe_params(base_estimator.get_params()),
                "calendar_numeric_features": list(CONDITION_CALENDAR_NUMERIC_COLS[condition]),
                "fold_assignment_digest": fold_digest,
                "fit_time_definition": (
                    "per-fold Pipeline.fit wall-clock seconds including in-fold preprocessing"
                ),
                "predict_time_definition": (
                    "per-fold Pipeline.predict wall-clock seconds including validation transform"
                ),
                "fold_rmse": agg["fold_rmse"],
                "fold_mse": agg["fold_mse"],
                "fold_mae": agg["fold_mae"],
                "fold_r2": agg["fold_r2"],
                "fold_fit_time_s": fold_fit_times,
                "fold_predict_time_s": fold_predict_times,
            }
            if effective_params is not None:
                entry["effective_hyperparameters"] = effective_params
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
) -> dict[str, Any]:
    """Compute B-vs-A and C-vs-A deltas per model plus EXP-0010 reproduction check."""
    by_pair = {(r["base_model"], r["condition"]): r for r in model_records}
    deltas_vs_a: dict[str, dict[str, dict[str, Any]]] = {}

    for model_name in MODEL_ORDER:
        ref_a = by_pair.get((model_name, CONDITION_A))
        if ref_a is None:
            continue
        deltas_vs_a[model_name] = {}
        for cond in (CONDITION_B, CONDITION_C):
            cand = by_pair.get((model_name, cond))
            if cand is None:
                continue
            fold_rmse_d = [
                float(nv - rv)
                for nv, rv in zip(cand["fold_rmse"], ref_a["fold_rmse"], strict=True)
            ]
            fold_mae_d = [
                float(nv - rv)
                for nv, rv in zip(cand["fold_mae"], ref_a["fold_mae"], strict=True)
            ]
            deltas_vs_a[model_name][cond] = {
                "delta_rmse": float(cand["cv_rmse_mean"] - ref_a["cv_rmse_mean"]),
                "pct_delta_rmse": float(_pct_delta(cand["cv_rmse_mean"], ref_a["cv_rmse_mean"])),
                "delta_mse": float(cand["cv_mse_mean"] - ref_a["cv_mse_mean"]),
                "pct_delta_mse": float(_pct_delta(cand["cv_mse_mean"], ref_a["cv_mse_mean"])),
                "delta_mae": float(cand["cv_mae_mean"] - ref_a["cv_mae_mean"]),
                "pct_delta_mae": float(_pct_delta(cand["cv_mae_mean"], ref_a["cv_mae_mean"])),
                "delta_r2": float(cand["cv_r2_mean"] - ref_a["cv_r2_mean"]),
                "fold_rmse_deltas": fold_rmse_d,
                "n_folds_better_rmse": int(sum(1 for d in fold_rmse_d if d < 0.0)),
                "fold_mae_deltas": fold_mae_d,
                "n_folds_better_mae": int(sum(1 for d in fold_mae_d if d < 0.0)),
                "n_folds_total": len(fold_rmse_d),
            }

    exp10_check: dict[str, dict[str, Any]] = {}
    exp10_path = Path(journal_dir) / EXPERIMENTS_SUBDIR / "EXP-0010.json"
    if exp10_path.is_file():
        data10 = json.loads(exp10_path.read_text(encoding="utf-8"))
        by_base10 = {m["base_model"]: m for m in data10.get("models", [])}
        for model_name in MODEL_ORDER:
            ref_a = by_pair.get((model_name, CONDITION_A))
            ref10 = by_base10.get(model_name)
            if ref_a and ref10:
                max_fold_diff = float(
                    np.max(
                        np.abs(
                            np.asarray(ref_a["fold_rmse"], dtype=float)
                            - np.asarray(ref10["fold_rmse"], dtype=float)
                        )
                    )
                )
                exp10_check[model_name] = {
                    "exp_0010_rmse_mean": float(ref10["cv_rmse_mean"]),
                    "exp_0011_cond_a_rmse_mean": float(ref_a["cv_rmse_mean"]),
                    "max_abs_fold_rmse_diff": max_fold_diff,
                    "reproduces_exp_0010": bool(max_fold_diff < 1e-6),
                }

    return {
        "deltas_vs_condition_a": deltas_vs_a,
        "exp_0010_reproduction_check": exp10_check,
    }


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0011_markdown(
    model_records: list[dict[str, Any]],
    comparisons: dict[str, Any],
    fold_verification: dict[str, Any],
    week_stats: dict[str, Any],
    *,
    n_train: int,
    n_test: int,
    seed: int,
) -> str:
    """Format EXP-0011 cyclic week encoding comparison results as Markdown."""
    digest = fold_verification["fold_assignment_digest"]
    lines = [
        "# EXP-0011 — Controlled Cyclic Week Encoding Experiment (5-Fold `GroupKFold`)",
        "",
        f"- **Target:** `{TARGET}` (original ADR units; MSE in ADR²; `ADR == 0` rows retained)",
        "- **Cyclic week formula:** "
        "`theta = 2 * pi * (ArrivalDateWeekNumber - 1) / 53`, "
        "`ArrivalWeekSin = sin(theta)`, `ArrivalWeekCos = cos(theta)`",
        f"- **Observed training week range:** `{week_stats['min_week']}..{week_stats['max_week']}` "
        f"(`{week_stats['n_unique_weeks']}` distinct weeks; `{week_stats['n_rows_week_53']}` "
        "training rows in week 53). Period `P = 53` matches SQL Server `DATEPART(wk, date)` "
        "(every calendar year spans 1..53) and prevents week 53 colliding onto week 1.",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}` untouched, "
        f"seed=`{seed}`)",
        "- **Validation protocol:** Exact EXP-0006 5-fold `GroupKFold(n_splits=5, shuffle=True, "
        f"random_state={seed})` grouped strictly on the 19 V1 features (digest `{digest}`, "
        "zero group overlap; group keys NOT redefined)",
        "",
        "## Cross-Validation Metrics (Training Split Only)",
        "",
        "| Model | Condition | Features | RMSE (mean ± std) | MSE (mean ± std) | "
        "MAE (mean ± std) | R² (mean ± std) | Mean Fit (s) | Total CV (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in model_records:
        lines.append(
            f"| {rec['base_model']} | {rec['condition_label']} | {rec['n_logical_features']} | "
            f"{rec['cv_rmse_mean']:.4f} ± {rec['cv_rmse_std']:.4f} | "
            f"{rec['cv_mse_mean']:.2f} ± {rec['cv_mse_std']:.2f} | "
            f"{rec['cv_mae_mean']:.4f} ± {rec['cv_mae_std']:.4f} | "
            f"{rec['cv_r2_mean']:.4f} ± {rec['cv_r2_std']:.4f} | "
            f"{rec['fit_time_mean_s']:.2f} | {rec['total_cv_time_s']:.2f} |"
        )

    deltas = comparisons.get("deltas_vs_condition_a", {})
    if deltas:
        lines.extend(["", "## Deltas vs. Condition A (Baseline Raw Week)", ""])
        for model_name in MODEL_ORDER:
            md = deltas.get(model_name, {})
            for cond in (CONDITION_B, CONDITION_C):
                d = md.get(cond)
                if not d:
                    continue
                f_str = ", ".join(f"{v:+.4f}" for v in d["fold_rmse_deltas"])
                lines.append(
                    f"- **{model_name} — {CONDITION_DISPLAY[cond]} vs. A:** "
                    f"ΔRMSE `{d['delta_rmse']:+.4f}` (`{d['pct_delta_rmse']:+.2f}%`), "
                    f"ΔMSE `{d['delta_mse']:+.2f}` (`{d['pct_delta_mse']:+.2f}%`), "
                    f"ΔMAE `{d['delta_mae']:+.4f}` (`{d['pct_delta_mae']:+.2f}%`), "
                    f"ΔR² `{d['delta_r2']:+.4f}` | "
                    f"RMSE folds improved: `{d['n_folds_better_rmse']}/{d['n_folds_total']}` "
                    f"(`[{f_str}]`), "
                    f"MAE folds improved: `{d['n_folds_better_mae']}/{d['n_folds_total']}`"
                )

    exp10_chk = comparisons.get("exp_0010_reproduction_check", {})
    if exp10_chk:
        lines.extend(["", "## EXP-0010 Baseline Reproduction Check (Condition A)", ""])
        for model_name, chk in exp10_chk.items():
            lines.append(
                f"- **{model_name}:** EXP-0010 RMSE `{chk['exp_0010_rmse_mean']:.4f}` vs. "
                f"EXP-0011 Cond A RMSE `{chk['exp_0011_cond_a_rmse_mean']:.4f}` "
                f"(max fold diff `{chk['max_abs_fold_rmse_diff']:.2e}`, "
                f"reproduced=`{chk['reproduces_exp_0010']}`)"
            )

    lines.append("")
    return "\n".join(lines)


def _build_reasoning(comparisons: dict[str, Any]) -> str:
    deltas = comparisons.get("deltas_vs_condition_a", {})
    parts: list[str] = []
    for model_name in MODEL_ORDER:
        md = deltas.get(model_name, {})
        db = md.get(CONDITION_B)
        dc = md.get(CONDITION_C)
        sub: list[str] = []
        if db:
            sub.append(
                f"B-A ΔRMSE={db['delta_rmse']:+.4f} ({db['pct_delta_rmse']:+.2f}%, "
                f"{db['n_folds_better_rmse']}/{db['n_folds_total']} folds), "
                f"ΔMAE={db['delta_mae']:+.4f} ({db['pct_delta_mae']:+.2f}%)"
            )
        if dc:
            sub.append(
                f"C-A ΔRMSE={dc['delta_rmse']:+.4f} ({dc['pct_delta_rmse']:+.2f}%, "
                f"{dc['n_folds_better_rmse']}/{dc['n_folds_total']} folds), "
                f"ΔMAE={dc['delta_mae']:+.4f} ({dc['pct_delta_mae']:+.2f}%)"
            )
        if sub:
            parts.append(f"{model_name}: " + " | ".join(sub))
    return (
        "5-fold GroupKFold cyclic week encoding experiment (period=53, "
        f"fold digest {EXPECTED_FOLD_DIGEST}): "
        + "; ".join(parts)
        + ". Marked 'completed' pending human review; held-out test set untouched."
    )


def _summarize_training_weeks(X_cal_train: pd.DataFrame) -> dict[str, Any]:
    cal = derive_calendar_features(X_cal_train[["date"]])
    wk = cal["ArrivalDateWeekNumber"]
    return {
        "period": WEEK_CYCLE_PERIOD,
        "min_week": int(wk.min()),
        "max_week": int(wk.max()),
        "n_unique_weeks": int(wk.nunique()),
        "n_rows_week_1": int((wk == 1).sum()),
        "n_rows_week_52": int((wk == 52).sum()),
        "n_rows_week_53": int((wk == 53).sum()),
    }


def run_exp_0011(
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
    expected_fold_digest: str | None = EXPECTED_FOLD_DIGEST,
    register_in_journal: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute EXP-0011, save isolated outputs, and optionally register in the journal."""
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
    actual_digest = fold_verification["fold_assignment_digest"]
    if expected_fold_digest is not None and actual_digest != expected_fold_digest:
        raise ValueError(
            f"GroupKFold digest mismatch: expected '{expected_fold_digest}', got '{actual_digest}'."
        )

    week_stats = _summarize_training_weeks(X_cal_train)

    summary_df, model_records = evaluate_cyclic_week_conditions(
        X_cal_train,
        y_train,
        folds=folds,
        fold_digest=actual_digest,
        seed=resolved_seed,
        estimators=estimators,
        verbose=verbose,
    )

    comparisons = _compute_comparisons(model_records, Path(journal_dir))

    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    summary_df.to_csv(csv_path, index=False)
    markdown = format_exp_0011_markdown(
        model_records,
        comparisons,
        fold_verification,
        week_stats,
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
        repro["package_versions"]["catboost"] = catboost.__version__

    record = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "recorded_at": timestamp,
        "provenance": "recorded_automatically",
        "stage": "preprocessing",
        "status": "completed",
        "hypothesis": (
            "Encoding ArrivalDateWeekNumber cyclically via sin/cos with period 53 "
            "(matching SQL Server DATEPART(wk) weeks 1..53) may capture smooth "
            "year-boundary seasonality (week 53 adjacent to week 1) and improve "
            "tree-model CV RMSE/MAE either replacing or augmenting raw week number."
        ),
        "changes": [
            "Compared three controlled week-encoding conditions (A: baseline raw week; "
            "B: replace raw week with ArrivalWeekSin/ArrivalWeekCos; C: keep raw week "
            "and add ArrivalWeekSin/ArrivalWeekCos) using theta = 2*pi*(week - 1)/53.",
            "Evaluated XGBRegressor, CatBoostRegressor, and RandomForestRegressor with "
            "identical untuned EXP-0010 configs and model-specific preprocessing.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units; MSE in ADR²; ADR == 0 rows retained; "
            "no target log transform).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 rows; unmodified).",
            f"Split: Locked 80/20 split (train={split_info['n_train']}, "
            f"test={split_info['n_test']} untouched, seed={resolved_seed}).",
            "Validation: Exact EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, "
            f"random_state={resolved_seed}) grouped strictly by the 19 V1 features "
            f"(digest={actual_digest}; groups not redefined).",
            "Shared models/shared/preprocessing/regression.py unmodified; "
            "no hyperparameter tuning, no pipeline integration, no ensembling.",
        ],
        "preprocessing_settings": {
            "version": "v1_plus_derived_plus_calendar_cyclic_week_comparison",
            "base_version": "v1_plus_derived_totals_plus_calendar",
            "v1_module": "models/shared/preprocessing/regression.py",
            "derived_module": (
                "src/hotel_booking/regression/experiments/exp_0005_derived_features.py"
            ),
            "calendar_module": (
                "src/hotel_booking/regression/experiments/exp_0009_calendar_features.py"
            ),
            "cyclic_module": (
                "src/hotel_booking/regression/experiments/exp_0011_cyclic_week_encoding.py"
            ),
            "cyclic_formula": {
                "angle": "2 * pi * (ArrivalDateWeekNumber - 1) / 53",
                "sin_feature": "ArrivalWeekSin = sin(angle)",
                "cos_feature": "ArrivalWeekCos = cos(angle)",
                "period": WEEK_CYCLE_PERIOD,
                "week_53_handling": (
                    "Under SQL Server DATEPART(wk, date) every calendar year spans weeks 1..53 "
                    "(740 training rows in week 53 across 2015-2016). Using P=53 maps every "
                    "week 1..53 uniquely on the unit circle with week 53 one step before week 1, "
                    "avoiding the week-53/week-1 collision produced by a naive P=52 formula."
                ),
            },
            "training_week_stats": week_stats,
            "conditions": {
                cond: {
                    "label": CONDITION_DISPLAY[cond],
                    "calendar_numeric_features": list(cols),
                }
                for cond, cols in CONDITION_CALENDAR_NUMERIC_COLS.items()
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
        "comparisons": comparisons,
        "reproducibility": repro,
        "models": model_records,
        "error": None,
        "decision": "Completed; pending human review before pipeline integration",
        "reasoning": _build_reasoning(comparisons),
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
        "comparisons": comparisons,
        "week_stats": week_stats,
        "output_paths": {
            "results_csv": csv_path,
            "results_json": json_path,
            "comparison_md": md_path,
        },
        "journal_paths": journal_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EXP-0011 (cyclic week encoding under 5-fold GroupKFold)."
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

    result = run_exp_0011(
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
