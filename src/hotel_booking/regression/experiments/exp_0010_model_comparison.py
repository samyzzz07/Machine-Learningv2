"""EXP-0010: Controlled comparison of CatBoost, LightGBM, and HistGradientBoostingRegressor.

Evaluates five candidate tree/boosting models on the exact locked EXP-0006 5-fold
``GroupKFold(n_splits=5, shuffle=True, random_state=42)`` splits (grouped strictly
by the 19 approved V1 features, fold digest ``939b68677866cd41``), using the same
24 booking-time features validated through EXP-0005 and EXP-0009:

- 19 approved V1 booking-time features (9 numeric + 10 categorical)
- 2 EXP-0005 derived booking totals (``TotalNights``, ``TotalGuests``) computed
  post-imputation inside each training fold
- 3 EXP-0009 arrival-date calendar features (``ArrivalDateWeekNumber``,
  ``ArrivalDateDayOfMonth``, ``ArrivalDayOfWeek``) derived deterministically
  from ``date``

Models compared (all untuned documented baselines on original ``ADR`` with
``ADR == 0`` rows retained; held-out test set untouched):
1. ``XGBRegressor`` (EXP-0009 reference; sparse OHE preprocessor)
2. ``RandomForestRegressor`` (EXP-0009 reference; sparse OHE preprocessor)
3. ``CatBoostRegressor`` (native categorical handling on all 11 categoricals)
4. ``LGBMRegressor`` (fold-fitted pandas ``CategoricalDtype`` with unseen -> ``pd.NA``)
5. ``HistGradientBoostingRegressor`` (fold-fitted ``OrdinalEncoder`` + native
   ``categorical_features`` splits, with ``min_frequency=10`` on ``Country``/``Agent``)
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
import lightgbm
import numpy as np
import pandas as pd
import xgboost
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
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
)
from hotel_booking.regression.experiments.exp_0006_grouped_cv import (  # noqa: E402
    build_and_verify_grouped_folds,
)
from hotel_booking.regression.experiments.exp_0007_adr_zero_sensitivity import (  # noqa: E402
    _aggregate_subset_folds,
    compute_subset_metrics,
)
from hotel_booking.regression.experiments.exp_0009_calendar_features import (  # noqa: E402
    CALENDAR_CATEGORICAL_NAMES,
    CALENDAR_NUMERIC_NAMES,
    build_exp_0009_preprocessor,
    derive_calendar_features,
    prepare_exp_0009_inputs,
)
from hotel_booking.regression.experiments.experiment_journal import (  # noqa: E402
    DEFAULT_JOURNAL_DIR,
    EXPERIMENTS_SUBDIR,
    capture_reproducibility_context,
    register_experiment,
)
from models.shared.preprocessing.regression import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CLEANED_PATH,
    FEATURES,
    FOLD_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
    prepare_features,
)

EXPERIMENT_ID = "EXP-0010"
EXPECTED_FOLD_DIGEST = "939b68677866cd41"
FEATURE_SET_TAG = "V1 + Derived + Calendar"
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0010"
EXP_CSV_FILENAME = "exp_0010_cv_results.csv"
EXP_JSON_FILENAME = "exp_0010_cv_results.json"
EXP_MD_FILENAME = "exp_0010_comparison.md"

BASE_NUMERIC_COLUMNS: tuple[str, ...] = tuple(NUMERIC_FEATURES) + CALENDAR_NUMERIC_NAMES
TABULAR_NUMERIC_COLUMNS: tuple[str, ...] = BASE_NUMERIC_COLUMNS + DERIVED_FEATURE_NAMES
TABULAR_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    tuple(CATEGORICAL_FEATURES) + CALENDAR_CATEGORICAL_NAMES
)
TABULAR_ALL_COLUMNS: tuple[str, ...] = TABULAR_NUMERIC_COLUMNS + TABULAR_CATEGORICAL_COLUMNS
HGBR_OTHER_CATEGORICALS: tuple[str, ...] = tuple(
    c for c in TABULAR_CATEGORICAL_COLUMNS if c not in FOLD_COLUMNS
)
HGBR_FOLD_CATEGORICALS: tuple[str, ...] = tuple(FOLD_COLUMNS)
HGBR_CAT_INDICES: list[int] = list(
    range(len(TABULAR_NUMERIC_COLUMNS), len(TABULAR_ALL_COLUMNS))
)

MODEL_ORDER: tuple[str, ...] = (
    "XGBRegressor",
    "RandomForestRegressor",
    "CatBoostRegressor",
    "LGBMRegressor",
    "HistGradientBoostingRegressor",
)


def _extract_raw_tabular_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Apply stateless V1 tidying and deterministic EXP-0009 calendar derivation."""
    if "date" not in X.columns:
        raise ValueError("Column 'date' is required to derive EXP-0009 calendar features.")
    v1_prepared = prepare_features(X[list(FEATURES)])
    cal = derive_calendar_features(X[["date"]])
    combined = pd.concat([v1_prepared, cal], axis=1)
    return combined


class _BaseFoldTabularPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-local numeric median imputation + EXP-0005 derived totals + EXP-0009 calendar."""

    def _fit_numeric(self, raw_df: pd.DataFrame) -> None:
        self.num_imputer_ = SimpleImputer(strategy="median")
        self.num_imputer_.fit(raw_df[list(BASE_NUMERIC_COLUMNS)].to_numpy(dtype=float))

    def _transform_numeric(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        imputed = self.num_imputer_.transform(
            raw_df[list(BASE_NUMERIC_COLUMNS)].to_numpy(dtype=float)
        )
        num_df = pd.DataFrame(imputed, columns=list(BASE_NUMERIC_COLUMNS), index=raw_df.index)
        comp = num_df[list(DERIVED_SOURCE_COLUMNS)].to_numpy(dtype=float)
        num_df["TotalNights"] = comp[:, 0] + comp[:, 1]
        num_df["TotalGuests"] = comp[:, 2] + comp[:, 3] + comp[:, 4]
        return num_df[list(TABULAR_NUMERIC_COLUMNS)]


class CatBoostTabularPreprocessor(_BaseFoldTabularPreprocessor):
    """Fold-safe tabular preprocessor for CatBoost native categorical handling.

    Imputes all 11 base numerics using training-fold medians, appends
    ``TotalNights`` and ``TotalGuests``, and converts all 11 categorical columns
    to plain Python ``str`` values stored in ``object`` dtype so CatBoost consumes
    them natively via ``cat_features`` without pandas 3.x ``StringDtype`` issues.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> CatBoostTabularPreprocessor:
        del y
        raw_df = _extract_raw_tabular_frame(X)
        self._fit_numeric(raw_df)
        self.seen_train_categories_: dict[str, list[str]] = {
            col: sorted(
                raw_df[col].astype("string").fillna("Unknown").astype(str).unique().tolist()
            )
            for col in TABULAR_CATEGORICAL_COLUMNS
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw_df = _extract_raw_tabular_frame(X)
        num_df = self._transform_numeric(raw_df)
        cat_data: dict[str, pd.Series] = {}
        for col in TABULAR_CATEGORICAL_COLUMNS:
            # Plain object series of Python str values for reliable CatBoost handling.
            vals = raw_df[col].astype("string").fillna("Unknown").to_list()
            cat_data[col] = pd.Series([str(v) for v in vals], index=raw_df.index, dtype=object)
        cat_df = pd.DataFrame(cat_data, index=raw_df.index)
        return pd.concat([num_df, cat_df], axis=1)[list(TABULAR_ALL_COLUMNS)]


class LightGBMTabularPreprocessor(_BaseFoldTabularPreprocessor):
    """Fold-safe tabular preprocessor for LightGBM native categorical handling.

    Learns the allowed category vocabulary strictly from each fold's training
    rows. During ``transform``, any value not present in that fold's training
    vocabulary is explicitly masked to ``pd.NA`` before converting to
    ``pandas.CategoricalDtype``, preventing both validation leakage and pandas
    3.1 deprecation warnings.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> LightGBMTabularPreprocessor:
        del y
        raw_df = _extract_raw_tabular_frame(X)
        self._fit_numeric(raw_df)
        self.categories_: dict[str, list[str]] = {}
        self.cat_dtypes_: dict[str, pd.CategoricalDtype] = {}
        for col in TABULAR_CATEGORICAL_COLUMNS:
            clean = raw_df[col].astype("string").fillna("Unknown")
            cats = sorted(str(v) for v in clean.unique().tolist())
            self.categories_[col] = cats
            self.cat_dtypes_[col] = pd.CategoricalDtype(categories=cats, ordered=False)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw_df = _extract_raw_tabular_frame(X)
        num_df = self._transform_numeric(raw_df)
        cat_data: dict[str, pd.Series] = {}
        for col in TABULAR_CATEGORICAL_COLUMNS:
            clean = raw_df[col].astype("string").fillna("Unknown")
            # Mask unseen validation categories to pd.NA before CategoricalDtype cast.
            masked = clean.where(clean.isin(self.categories_[col]), pd.NA)
            cat_data[col] = masked.astype(self.cat_dtypes_[col])
        cat_df = pd.DataFrame(cat_data, index=raw_df.index)
        return pd.concat([num_df, cat_df], axis=1)[list(TABULAR_ALL_COLUMNS)]


class HGBRTabularPreprocessor(_BaseFoldTabularPreprocessor):
    """Fold-safe tabular preprocessor for HistGradientBoostingRegressor native splits.

    Produces a dense float64 array ``[13 numeric | 11 ordinal-encoded categorical]``
    where categorical encoders are fitted strictly on each training fold:
    - Low-cardinality categoricals (9 cols): ``OrdinalEncoder`` with unseen/missing -> ``np.nan``.
    - High-cardinality ``FOLD_COLUMNS`` (``Country``, ``Agent``): ``OrdinalEncoder``
      with ``min_frequency=10`` (matching V1's rare-category threshold and guaranteeing
      cardinality stays safely under HGBR's ``max_bins=255`` limit) and unseen -> ``np.nan``.
    """

    def __init__(self, min_frequency: int | None = 10) -> None:
        self.min_frequency = min_frequency

    def fit(self, X: pd.DataFrame, y: Any = None) -> HGBRTabularPreprocessor:
        del y
        raw_df = _extract_raw_tabular_frame(X)
        self._fit_numeric(raw_df)

        self.other_encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
            encoded_missing_value=np.nan,
        )
        self.fold_encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
            encoded_missing_value=np.nan,
            min_frequency=self.min_frequency,
        )

        other_arr = self._extract_cat_array(raw_df, HGBR_OTHER_CATEGORICALS)
        fold_arr = self._extract_cat_array(raw_df, HGBR_FOLD_CATEGORICALS)
        self.other_encoder_.fit(other_arr)
        self.fold_encoder_.fit(fold_arr)
        self.output_columns_ = (
            list(TABULAR_NUMERIC_COLUMNS)
            + list(HGBR_OTHER_CATEGORICALS)
            + list(HGBR_FOLD_CATEGORICALS)
        )
        return self

    @staticmethod
    def _extract_cat_array(raw_df: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
        cols = [
            [str(v) for v in raw_df[c].astype("string").fillna("Unknown").to_list()]
            for c in columns
        ]
        return np.column_stack(cols).astype(object)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        raw_df = _extract_raw_tabular_frame(X)
        num_arr = self._transform_numeric(raw_df).to_numpy(dtype=float)
        other_enc = self.other_encoder_.transform(
            self._extract_cat_array(raw_df, HGBR_OTHER_CATEGORICALS)
        )
        fold_enc = self.fold_encoder_.transform(
            self._extract_cat_array(raw_df, HGBR_FOLD_CATEGORICALS)
        )
        return np.hstack([num_arr, other_enc, fold_enc]).astype(float)


def build_catboost_baseline(seed: int = 42) -> CatBoostRegressor:
    """Untuned CatBoostRegressor baseline with native categorical handling."""
    return CatBoostRegressor(
        loss_function="RMSE",
        cat_features=list(TABULAR_CATEGORICAL_COLUMNS),
        random_seed=seed,
        thread_count=-1,
        allow_writing_files=False,
        verbose=0,
    )


def build_lightgbm_baseline(seed: int = 42) -> LGBMRegressor:
    """Untuned LGBMRegressor baseline using native pandas categorical support."""
    return LGBMRegressor(
        objective="regression",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def build_hgbr_baseline(seed: int = 42) -> HistGradientBoostingRegressor:
    """Untuned HistGradientBoostingRegressor baseline with native categorical splits.

    Sets ``early_stopping=False`` so HGBR trains on 100% of each fold's training
    partition (consistent with XGBoost, LightGBM, CatBoost, and Random Forest)
    rather than holding out an internal 10% validation slice.
    """
    return HistGradientBoostingRegressor(
        loss="squared_error",
        categorical_features=list(HGBR_CAT_INDICES),
        early_stopping=False,
        random_state=seed,
    )


def build_exp_0010_pipelines(
    seed: int = 42,
    *,
    estimators: dict[str, Any] | None = None,
) -> dict[str, tuple[Pipeline, str]]:
    """Build unfitted (Pipeline, categorical_strategy_summary) for all 5 models."""
    baselines = build_baseline_models(seed=seed)
    default_estimators: dict[str, Any] = {
        "XGBRegressor": build_xgboost_baseline(seed=seed),
        "RandomForestRegressor": baselines["RandomForestRegressor"],
        "CatBoostRegressor": build_catboost_baseline(seed=seed),
        "LGBMRegressor": build_lightgbm_baseline(seed=seed),
        "HistGradientBoostingRegressor": build_hgbr_baseline(seed=seed),
    }
    if estimators is not None:
        default_estimators = estimators

    specs: dict[str, tuple[Any, str]] = {
        "XGBRegressor": (
            build_exp_0009_preprocessor(),
            "EXP-0009 sparse OneHotEncoder (min_frequency=10 on Country/Agent; "
            "handle_unknown='ignore' on other 9 categoricals)",
        ),
        "RandomForestRegressor": (
            build_exp_0009_preprocessor(),
            "EXP-0009 sparse OneHotEncoder (min_frequency=10 on Country/Agent; "
            "handle_unknown='ignore' on other 9 categoricals)",
        ),
        "CatBoostRegressor": (
            CatBoostTabularPreprocessor(),
            "CatBoost native ordered target statistics on all 11 categorical columns "
            "(plain string/object dtype; unseen validation categories handled natively)",
        ),
        "LGBMRegressor": (
            LightGBMTabularPreprocessor(),
            "LightGBM native pandas CategoricalDtype fitted per training fold "
            "(unseen validation categories masked to pd.NA before cast)",
        ),
        "HistGradientBoostingRegressor": (
            HGBRTabularPreprocessor(min_frequency=10),
            "Fold-fitted OrdinalEncoder (min_frequency=10 on Country/Agent, unseen -> np.nan) "
            "+ native HGBR categorical_features splits (early_stopping=False)",
        ),
    }

    pipelines: dict[str, tuple[Pipeline, str]] = {}
    for model_name in MODEL_ORDER:
        if model_name not in default_estimators:
            continue
        preproc, cat_strategy = specs[model_name]
        pipelines[model_name] = (
            Pipeline([("preprocessor", preproc), ("model", default_estimators[model_name])]),
            cat_strategy,
        )
    return pipelines


def _extract_effective_catboost_params(fitted_cb: CatBoostRegressor) -> dict[str, Any]:
    """Capture actual effective fitted CatBoost hyperparameters (e.g. auto learning_rate)."""
    all_params = fitted_cb.get_all_params()
    keys = (
        "loss_function",
        "iterations",
        "learning_rate",
        "depth",
        "l2_leaf_reg",
        "random_seed",
        "one_hot_max_size",
        "border_count",
        "grow_policy",
        "bootstrap_type",
        "subsample",
        "rsm",
        "leaf_estimation_method",
    )
    selected = {k: all_params[k] for k in keys if k in all_params}
    return _json_safe_params(selected)


def _clone_fold_pipeline(base_pipeline: Pipeline) -> Pipeline:
    """Clone a pipeline cleanly for each fold, handling CatBoost's cat_features copy."""
    preproc = clone(base_pipeline.named_steps["preprocessor"])
    model = base_pipeline.named_steps["model"]
    if isinstance(model, CatBoostRegressor):
        model_clone = type(model)(**model.get_params(deep=False))
    else:
        model_clone = clone(model)
    return Pipeline([("preprocessor", preproc), ("model", model_clone)])


def _config_label(model_name: str) -> str:
    return f"{model_name} ({FEATURE_SET_TAG})"


def evaluate_exp_0010_models(
    X_cal_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fold_digest: str,
    seed: int = 42,
    estimators: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate all five candidates on the exact same verified GroupKFold splits."""
    if not X_cal_train.index.equals(y_train.index):
        raise ValueError("Training features and target do not share identical row indices.")

    y_arr = y_train.to_numpy(dtype=float)
    pipelines = build_exp_0010_pipelines(seed=seed, estimators=estimators)

    summary_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for model_name, (base_pipeline, cat_strategy) in pipelines.items():
        label = _config_label(model_name)
        base_estimator = base_pipeline.named_steps["model"]
        is_xgb = isinstance(base_estimator, XGBRegressor)
        is_cb = isinstance(base_estimator, CatBoostRegressor)
        is_hgbr = isinstance(base_estimator, HistGradientBoostingRegressor)

        if verbose:
            print(f"Running {len(folds)}-fold GroupKFold: {label} ...", flush=True)

        fold_metrics: list[dict[str, Any]] = []
        fold_fit_times: list[float] = []
        fold_predict_times: list[float] = []
        effective_params: dict[str, Any] | None = None

        t_all0 = time.perf_counter()
        for tr_idx, val_idx in folds:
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
                elif is_hgbr:
                    effective_params = _json_safe_params(
                        {
                            **fitted_est.get_params(),
                            "fitted_n_iter": int(fitted_est.n_iter_),
                        }
                    )

            t_pred0 = time.perf_counter()
            y_pred = np.asarray(fold_pipe.predict(X_cal_train.iloc[val_idx]), dtype=float)
            pred_s = time.perf_counter() - t_pred0
            fold_predict_times.append(float(pred_s))

            if not np.isfinite(y_pred).all():
                raise ValueError(f"{label} produced non-finite validation predictions.")
            fold_metrics.append(compute_subset_metrics(y_arr[val_idx], y_pred))
        total_s = time.perf_counter() - t_all0

        agg = _aggregate_subset_folds(fold_metrics)
        summary_row = {
            "model": label,
            "base_model": model_name,
            "feature_set": FEATURE_SET_TAG,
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
            "categorical_handling": cat_strategy,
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
                f"R²={agg['r2_mean']:.4f}, fit={np.mean(fold_fit_times):.2f}s, "
                f"pred={np.mean(fold_predict_times):.2f}s, total={total_s:.2f}s",
                flush=True,
            )

    return pd.DataFrame(summary_rows), model_records


def _pct_delta(new_val: float, ref_val: float) -> float:
    if ref_val == 0.0:
        return 0.0
    return ((new_val - ref_val) / abs(ref_val)) * 100.0


def _compute_reference_comparisons(
    model_records: list[dict[str, Any]],
    journal_dir: Path,
) -> dict[str, Any]:
    """Compare all 5 models against XGBoost reference, EXP-0009, and EXP-0006."""
    by_base = {r["base_model"]: r for r in model_records}
    xgb_ref = by_base.get("XGBRegressor")

    vs_xgb_ref: dict[str, dict[str, Any]] = {}
    if xgb_ref is not None:
        for rec in model_records:
            name = rec["base_model"]
            if name == "XGBRegressor":
                continue
            fold_rmse_d = [
                float(nv - rv)
                for nv, rv in zip(rec["fold_rmse"], xgb_ref["fold_rmse"], strict=True)
            ]
            fold_mae_d = [
                float(nv - rv)
                for nv, rv in zip(rec["fold_mae"], xgb_ref["fold_mae"], strict=True)
            ]
            vs_xgb_ref[name] = {
                "delta_rmse": float(rec["cv_rmse_mean"] - xgb_ref["cv_rmse_mean"]),
                "pct_delta_rmse": float(_pct_delta(rec["cv_rmse_mean"], xgb_ref["cv_rmse_mean"])),
                "delta_mse": float(rec["cv_mse_mean"] - xgb_ref["cv_mse_mean"]),
                "pct_delta_mse": float(_pct_delta(rec["cv_mse_mean"], xgb_ref["cv_mse_mean"])),
                "delta_mae": float(rec["cv_mae_mean"] - xgb_ref["cv_mae_mean"]),
                "pct_delta_mae": float(_pct_delta(rec["cv_mae_mean"], xgb_ref["cv_mae_mean"])),
                "delta_r2": float(rec["cv_r2_mean"] - xgb_ref["cv_r2_mean"]),
                "fold_rmse_deltas": fold_rmse_d,
                "n_folds_better_rmse": int(sum(1 for d in fold_rmse_d if d < 0.0)),
                "fold_mae_deltas": fold_mae_d,
                "n_folds_better_mae": int(sum(1 for d in fold_mae_d if d < 0.0)),
                "n_folds_total": len(fold_rmse_d),
            }

    exp09_check: dict[str, dict[str, Any]] = {}
    exp09_path = Path(journal_dir) / EXPERIMENTS_SUBDIR / "EXP-0009.json"
    if exp09_path.is_file():
        data09 = json.loads(exp09_path.read_text(encoding="utf-8"))
        by_name09 = {m["model"]: m for m in data09.get("models", [])}
        for model_name in ("XGBRegressor", "RandomForestRegressor"):
            cur = by_base.get(model_name)
            ref09 = by_name09.get(f"{model_name} (V1 + Derived + Calendar)")
            if cur and ref09:
                max_fold_diff = float(
                    np.max(
                        np.abs(
                            np.asarray(cur["fold_rmse"], dtype=float)
                            - np.asarray(ref09["fold_rmse"], dtype=float)
                        )
                    )
                )
                exp09_check[model_name] = {
                    "exp_0009_rmse_mean": float(ref09["cv_rmse_mean"]),
                    "exp_0010_rmse_mean": float(cur["cv_rmse_mean"]),
                    "exp_0009_mae_mean": float(ref09["cv_mae_mean"]),
                    "exp_0010_mae_mean": float(cur["cv_mae_mean"]),
                    "max_abs_fold_rmse_diff": max_fold_diff,
                    "reproduces_exp_0009": bool(max_fold_diff < 1e-6),
                }

    exp06_context: dict[str, dict[str, Any]] = {}
    exp06_path = Path(journal_dir) / EXPERIMENTS_SUBDIR / "EXP-0006.json"
    if exp06_path.is_file():
        data06 = json.loads(exp06_path.read_text(encoding="utf-8"))
        for m in data06.get("models", []):
            if m.get("model") in (
                "XGBRegressor (V1 + Derived)",
                "RandomForestRegressor (V1 + Derived)",
            ):
                exp06_context[m["model"]] = {
                    "feature_set": "V1 + Derived (without EXP-0009 calendar features)",
                    "cv_rmse_mean": float(m["cv_rmse_mean"]),
                    "cv_rmse_std": float(m["cv_rmse_std"]),
                    "cv_mae_mean": float(m["cv_mae_mean"]),
                    "cv_mae_std": float(m["cv_mae_std"]),
                    "cv_r2_mean": float(m["cv_r2_mean"]),
                    "cv_r2_std": float(m["cv_r2_std"]),
                }

    return {
        "vs_xgb_calendar_reference": vs_xgb_ref,
        "exp_0009_reproduction_check": exp09_check,
        "exp_0006_reference_context": exp06_context,
    }


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0010_markdown(
    model_records: list[dict[str, Any]],
    comparisons: dict[str, Any],
    fold_verification: dict[str, Any],
    *,
    n_train: int,
    n_test: int,
    seed: int,
) -> str:
    """Format EXP-0010 five-model comparison results as Markdown."""
    digest = fold_verification["fold_assignment_digest"]
    lines = [
        "# EXP-0010 — Controlled Comparison: CatBoost, LightGBM, and HistGradientBoostingRegressor",
        "",
        f"- **Target:** `{TARGET}` (original ADR units; MSE in ADR²; `ADR == 0` rows retained)",
        "- **Feature set (identical 24 logical features across all 5 models):** "
        "19 V1 features + `TotalNights` + `TotalGuests` (EXP-0005) + "
        "`ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `ArrivalDayOfWeek` (EXP-0009)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}` untouched, "
        f"seed=`{seed}`)",
        "- **Validation protocol:** Exact EXP-0006 5-fold `GroupKFold(n_splits=5, shuffle=True, "
        f"random_state={seed})` grouped strictly on the 19 V1 features (digest `{digest}`, "
        "zero group overlap; group keys NOT redefined)",
        "",
        "## Cross-Validation Metrics (Training Split Only)",
        "",
        "| Model | RMSE (mean ± std) | MSE (mean ± std) | MAE (mean ± std) | R² (mean ± std) | "
        "Mean Fit (s) | Mean Pred (s) | Total CV (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in model_records:
        lines.append(
            f"| {rec['base_model']} | "
            f"{rec['cv_rmse_mean']:.4f} ± {rec['cv_rmse_std']:.4f} | "
            f"{rec['cv_mse_mean']:.2f} ± {rec['cv_mse_std']:.2f} | "
            f"{rec['cv_mae_mean']:.4f} ± {rec['cv_mae_std']:.4f} | "
            f"{rec['cv_r2_mean']:.4f} ± {rec['cv_r2_std']:.4f} | "
            f"{rec['fit_time_mean_s']:.2f} | {rec['predict_time_mean_s']:.3f} | "
            f"{rec['total_cv_time_s']:.2f} |"
        )

    vs_xgb = comparisons.get("vs_xgb_calendar_reference", {})
    if vs_xgb:
        lines.extend(["", "## Delta vs. `XGBRegressor (V1 + Derived + Calendar)` Reference", ""])
        for name, d in vs_xgb.items():
            f_str = ", ".join(f"{v:+.4f}" for v in d["fold_rmse_deltas"])
            lines.append(
                f"- **{name}:** "
                f"ΔRMSE `{d['delta_rmse']:+.4f}` (`{d['pct_delta_rmse']:+.2f}%`), "
                f"ΔMSE `{d['delta_mse']:+.2f}` (`{d['pct_delta_mse']:+.2f}%`), "
                f"ΔMAE `{d['delta_mae']:+.4f}` (`{d['pct_delta_mae']:+.2f}%`), "
                f"ΔR² `{d['delta_r2']:+.4f}` | "
                f"RMSE folds better: `{d['n_folds_better_rmse']}/{d['n_folds_total']}` "
                f"(`[{f_str}]`), "
                f"MAE folds better: `{d['n_folds_better_mae']}/{d['n_folds_total']}`"
            )

    exp09_chk = comparisons.get("exp_0009_reproduction_check", {})
    if exp09_chk:
        lines.extend(["", "## EXP-0009 Reference Reproduction Check (Same 24 Features)", ""])
        for name, chk in exp09_chk.items():
            lines.append(
                f"- **{name}:** EXP-0009 RMSE `{chk['exp_0009_rmse_mean']:.4f}` vs. "
                f"EXP-0010 RMSE `{chk['exp_0010_rmse_mean']:.4f}` "
                f"(max fold diff `{chk['max_abs_fold_rmse_diff']:.2e}`, "
                f"reproduced=`{chk['reproduces_exp_0009']}`)"
            )

    exp06_ctx = comparisons.get("exp_0006_reference_context", {})
    if exp06_ctx:
        lines.extend(
            [
                "",
                "## EXP-0006 GroupKFold Context (Different Feature Set: Without Calendar Features)",
                "",
                "> Note: EXP-0006 evaluated `V1 + Derived` (21 features, **without** the 3 "
                "EXP-0009 calendar features) on the same GroupKFold splits (`939b68677866cd41`). "
                "Listed for historical context only — not a direct same-feature comparison.",
                "",
            ]
        )
        for label, info in exp06_ctx.items():
            lines.append(
                f"- **{label}:** RMSE `{info['cv_rmse_mean']:.4f} ± {info['cv_rmse_std']:.4f}`, "
                f"MAE `{info['cv_mae_mean']:.4f} ± {info['cv_mae_std']:.4f}`, "
                f"R² `{info['cv_r2_mean']:.4f} ± {info['cv_r2_std']:.4f}`"
            )

    lines.extend(["", "## Categorical Handling Differences (All Fold-Local)", ""])
    for rec in model_records:
        lines.append(f"- **{rec['base_model']}:** {rec['categorical_handling']}")

    lines.append("")
    return "\n".join(lines)


def _build_reasoning(model_records: list[dict[str, Any]]) -> str:
    ranked_rmse = sorted(model_records, key=lambda r: r["cv_rmse_mean"])
    ranked_mae = sorted(model_records, key=lambda r: r["cv_mae_mean"])
    best_rmse = ranked_rmse[0]
    best_mae = ranked_mae[0]
    summary = "; ".join(
        f"{r['base_model']}: RMSE={r['cv_rmse_mean']:.4f}±{r['cv_rmse_std']:.4f}, "
        f"MAE={r['cv_mae_mean']:.4f}, R²={r['cv_r2_mean']:.4f}"
        for r in ranked_rmse
    )
    return (
        f"5-fold GroupKFold model comparison completed on identical V1+Derived+Calendar features "
        f"(fold digest {EXPECTED_FOLD_DIGEST}): {summary}. "
        f"Best RMSE: {best_rmse['base_model']} ({best_rmse['cv_rmse_mean']:.4f}); "
        f"Best MAE: {best_mae['base_model']} ({best_mae['cv_mae_mean']:.4f}). "
        "Marked 'completed' pending human review; held-out test set untouched."
    )


def run_exp_0010(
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
    """Execute EXP-0010, save isolated outputs, and optionally register in the journal."""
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

    summary_df, model_records = evaluate_exp_0010_models(
        X_cal_train,
        y_train,
        folds=folds,
        fold_digest=actual_digest,
        seed=resolved_seed,
        estimators=estimators,
        verbose=verbose,
    )

    comparisons = _compute_reference_comparisons(model_records, Path(journal_dir))

    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    summary_df.to_csv(csv_path, index=False)
    markdown = format_exp_0010_markdown(
        model_records,
        comparisons,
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
        repro["package_versions"]["catboost"] = catboost.__version__
        repro["package_versions"]["lightgbm"] = lightgbm.__version__

    record = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "recorded_at": timestamp,
        "provenance": "recorded_automatically",
        "stage": "model_comparison",
        "status": "completed",
        "hypothesis": (
            "Tree-boosting models with native categorical handling (CatBoostRegressor, "
            "LGBMRegressor, and HistGradientBoostingRegressor) may outperform sparse "
            "one-hot encoded XGBRegressor and RandomForestRegressor on the 24-feature "
            "V1 + Derived + Calendar booking feature set under strict 5-fold GroupKFold CV."
        ),
        "changes": [
            "Added controlled 5-model comparison evaluating XGBRegressor, RandomForestRegressor, "
            "CatBoostRegressor, LGBMRegressor, and HistGradientBoostingRegressor on the exact "
            "same 24 logical features (19 V1 + TotalNights/TotalGuests + 3 EXP-0009 calendar).",
            "Implemented fold-local native categorical preprocessors for CatBoost, LightGBM "
            "(unseen validation categories masked to pd.NA before CategoricalDtype cast), and "
            "HistGradientBoostingRegressor (OrdinalEncoder with min_frequency=10 on Country/Agent "
            "+ native categorical_features splits, early_stopping=False).",
            "Reused EXP-0009 sparse OHE preprocessor and exact estimators for XGBoost and "
            "Random Forest references.",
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
            "no hyperparameter tuning, no PCA, no ensembling.",
        ],
        "preprocessing_settings": {
            "version": "v1_plus_derived_totals_plus_calendar_model_comparison",
            "logical_feature_count": len(TABULAR_ALL_COLUMNS),
            "numeric_features": list(TABULAR_NUMERIC_COLUMNS),
            "categorical_features": list(TABULAR_CATEGORICAL_COLUMNS),
            "v1_module": "models/shared/preprocessing/regression.py",
            "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py",
            "calendar_module": "src/hotel_booking/regression/exp_0009_calendar_features.py",
            "comparison_module": "src/hotel_booking/regression/exp_0010_model_comparison.py",
            "categorical_handling_by_model": {
                r["base_model"]: r["categorical_handling"] for r in model_records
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
        "decision": "Completed; pending human review before accepting or tuning",
        "reasoning": _build_reasoning(model_records),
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
        "output_paths": {
            "results_csv": csv_path,
            "results_json": json_path,
            "comparison_md": md_path,
        },
        "journal_paths": journal_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EXP-0010 (CatBoost, LightGBM, HGBR, XGBoost, RF under 5-fold GroupKFold)."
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

    result = run_exp_0010(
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
