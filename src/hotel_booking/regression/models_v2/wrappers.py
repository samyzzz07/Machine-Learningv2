"""Migrated regression wrappers, target transforms, and two-stage hybrid models."""

from __future__ import annotations

import copy
import inspect
import shutil
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from hotel_booking.leakage.guards import (
    OTB_FEATURE_COLUMNS,
    SETTLED_PRIOR_FEATURE_COLUMNS,
    CausalBookingPaceTransformer,
    FoldSafeTargetEncoder,
    SettledSeasonPriorTransformer,
    arrival_dates_from_features,
    booking_dates_from_features,
    checkout_dates_from_features,
    chronological_holdout_indices,
    compute_recency_weights,
    near_duplicate_groups,
)
from hotel_booking.regression.preprocessing_v2 import (
    V2_CATEGORICAL_FEATURES,
    build_preprocessor_for_contract,
)

_CUDA_CACHE: bool | None = None


def cuda_available() -> bool:
    """Return True when a CUDA GPU is usable; cached and safe on CPU-only hosts."""
    global _CUDA_CACHE
    if _CUDA_CACHE is not None:
        return _CUDA_CACHE
    found = False
    try:
        import torch  # type: ignore[import-not-found]

        found = bool(torch.cuda.is_available())
    except Exception:
        found = shutil.which("nvidia-smi") is not None
    _CUDA_CACHE = found
    return found


def safe_clone(estimator: Any) -> Any:
    """Clone *estimator* safely, falling back cleanly for CatBoost ``cat_features`` params."""
    try:
        return clone(estimator)
    except RuntimeError:
        if isinstance(estimator, Pipeline):
            steps = [(name, safe_clone(step)) for name, step in estimator.steps]
            if isinstance(estimator, RecencyWeightedPipeline):
                return RecencyWeightedPipeline(
                    steps=steps,
                    memory=estimator.memory,
                    verbose=estimator.verbose,
                    recency_half_life_days=estimator.recency_half_life_days,
                )
            return Pipeline(steps=steps, memory=estimator.memory, verbose=estimator.verbose)
        if hasattr(estimator, "get_params"):
            raw_params = estimator.get_params(deep=False)
            cloned_params = {
                k: safe_clone(v) if hasattr(v, "get_params") else copy.deepcopy(v)
                for k, v in raw_params.items()
            }
            return type(estimator)(**cloned_params)
        return copy.deepcopy(estimator)


def _estimator_accepts_sample_weight(est: Any) -> bool:
    try:
        sig = inspect.signature(est.fit)
    except (TypeError, ValueError):
        return False
    return "sample_weight" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _fit_with_optional_sample_weight(
    est: Any,
    X: Any,
    y: Any,
    sample_weight: np.ndarray | None,
) -> Any:
    if sample_weight is not None and _estimator_accepts_sample_weight(est):
        return est.fit(X, y, sample_weight=sample_weight)
    return est.fit(X, y)


def _to_dense(X: Any) -> np.ndarray:
    if sparse.issparse(X):
        return np.asarray(X.toarray(), dtype="float64")
    return np.asarray(X, dtype="float64")


# ---------------------------------------------------------------------------
# Target wrappers & recency-weighted pipeline
# ---------------------------------------------------------------------------


class RecencyWeightedPipeline(Pipeline):
    """Pipeline applying fold-local exponential recency weights strictly during ``fit``."""

    def __init__(
        self,
        steps: list[tuple[str, Any]],
        *,
        memory: Any = None,
        verbose: bool = False,
        recency_half_life_days: float | None = 180.0,
    ) -> None:
        super().__init__(steps=steps, memory=memory, verbose=verbose)
        self.recency_half_life_days = recency_half_life_days

    def fit(self, X: Any, y: Any = None, **params: Any) -> RecencyWeightedPipeline:
        fit_params = dict(params)
        if self.recency_half_life_days is not None and isinstance(X, pd.DataFrame) and self.steps:
            last_name, last_est = self.steps[-1]
            sw_key = f"{last_name}__sample_weight"
            if sw_key not in fit_params and _estimator_accepts_sample_weight(last_est):
                w = compute_recency_weights(X, self.recency_half_life_days)
                if w is not None:
                    fit_params[sw_key] = w
        return super().fit(X, y, **fit_params)


class WinsorizedTargetRegressor(RegressorMixin, BaseEstimator):
    """Clip training-fold targets at fold-local quantiles inside ``fit``."""

    def __init__(
        self,
        estimator: Any = None,
        lower_quantile: float = 0.0,
        upper_quantile: float = 0.995,
    ) -> None:
        self.estimator = estimator
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: np.ndarray | None = None,
    ) -> WinsorizedTargetRegressor:
        if self.estimator is None:
            raise ValueError("WinsorizedTargetRegressor requires an estimator instance.")
        yt = np.asarray(y, dtype="float64")
        finite = np.isfinite(yt)
        self.lower_bound_ = (
            float(np.quantile(yt[finite], self.lower_quantile))
            if (0.0 < float(self.lower_quantile) < 1.0 and finite.any())
            else -np.inf
        )
        self.upper_bound_ = (
            float(np.quantile(yt[finite], self.upper_quantile))
            if (0.0 < float(self.upper_quantile) < 1.0 and finite.any())
            else np.inf
        )
        y_clipped = np.clip(yt, self.lower_bound_, self.upper_bound_)
        self.estimator_ = _fit_with_optional_sample_weight(
            safe_clone(self.estimator), X, y_clipped, sample_weight
        )
        if hasattr(X, "shape") and len(X.shape) > 1:
            self.n_features_in_ = int(X.shape[1])
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return np.asarray(self.estimator_.predict(X), dtype="float64")


def _fit_log_calibration(
    yt: np.ndarray,
    y_log: np.ndarray,
    pred_log: np.ndarray,
    calib_mode: str,
) -> float:
    if calib_mode == "median":
        return 1.0
    if calib_mode == "duan":
        resid = y_log - pred_log
        finite = np.isfinite(resid)
        if not finite.any():
            return 1.0
        return float(np.clip(np.mean(np.exp(np.clip(resid[finite], -5.0, 5.0))), 0.5, 5.0))
    if calib_mode == "l1_calib":
        pred_raw = np.expm1(np.clip(pred_log, -20.0, 20.0))
        pos = np.isfinite(yt) & np.isfinite(pred_raw) & (yt > 0.0) & (pred_raw > 1.0)
        if not pos.any():
            return 1.0
        return float(np.clip(np.median(yt[pos] / pred_raw[pos]), 0.85, 1.15))
    raise ValueError(f"Unsupported calib_mode={calib_mode!r}")


def _invert_log_prediction(
    pred_log: np.ndarray,
    calib_mode: str,
    scale: float,
) -> np.ndarray:
    clipped = np.clip(pred_log, -20.0, 20.0)
    if calib_mode == "duan":
        return np.clip(np.exp(clipped) * float(scale) - 1.0, 0.0, None)
    raw = np.expm1(clipped)
    if calib_mode == "l1_calib":
        return np.clip(float(scale) * raw, 0.0, None)
    if calib_mode == "median":
        return np.clip(raw, 0.0, None)
    raise ValueError(f"Unsupported calib_mode={calib_mode!r}")


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit any regressor on ``log1p(y)`` with fold-local clipping and calibration."""

    def __init__(
        self,
        estimator: Any = None,
        y_clip_quantile: float | None = 0.995,
        calib_mode: str = "duan",
    ) -> None:
        self.estimator = estimator
        self.y_clip_quantile = y_clip_quantile
        self.calib_mode = calib_mode

    def _build_base_estimator(self) -> Any:
        if self.estimator is None:
            raise ValueError("LogTargetRegressor requires an estimator instance.")
        return safe_clone(self.estimator)

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: np.ndarray | None = None,
    ) -> LogTargetRegressor:
        yt = np.asarray(y, dtype="float64")
        finite = np.isfinite(yt)
        q = self.y_clip_quantile
        self.upper_bound_ = (
            float(np.quantile(yt[finite], float(q)))
            if (q is not None and 0.0 < float(q) < 1.0 and finite.any())
            else np.inf
        )
        y_clip = np.clip(yt, None, self.upper_bound_) if np.isfinite(self.upper_bound_) else yt
        y_log = np.log1p(np.clip(y_clip, 0.0, None))
        base = self._build_base_estimator()
        self.estimator_ = _fit_with_optional_sample_weight(base, X, y_log, sample_weight)
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        self.scale_ = _fit_log_calibration(y_clip, y_log, pred_log, self.calib_mode)
        if hasattr(X, "shape") and len(X.shape) > 1:
            self.n_features_in_ = int(X.shape[1])
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimator_", "scale_"])
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        return _invert_log_prediction(pred_log, self.calib_mode, self.scale_)


class LogXGBRegressor(LogTargetRegressor):
    """Flat-parameter preset of :class:`LogTargetRegressor` wrapping ``XGBRegressor``."""

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.04,
        max_depth: int = 6,
        min_child_weight: float = 20.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.75,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        objective: str = "reg:squarederror",
        y_clip_quantile: float | None = 0.995,
        calib_mode: str = "duan",
        seed: int = 42,
    ) -> None:
        super().__init__(estimator=None, y_clip_quantile=y_clip_quantile, calib_mode=calib_mode)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.objective = objective
        self.seed = seed

    def _build_base_estimator(self) -> Any:
        from xgboost import XGBRegressor

        params: dict[str, Any] = {
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "max_depth": int(self.max_depth),
            "min_child_weight": float(self.min_child_weight),
            "subsample": float(self.subsample),
            "colsample_bytree": float(self.colsample_bytree),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
            "objective": self.objective,
            "enable_categorical": True,
            "tree_method": "hist",
            "random_state": int(self.seed),
            "n_jobs": -1,
        }
        if cuda_available():
            params["device"] = "cuda"
        return XGBRegressor(**params)


class LogLGBMRegressor(LogTargetRegressor):
    """Flat-parameter preset of :class:`LogTargetRegressor` wrapping ``LGBMRegressor``."""

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.04,
        num_leaves: int = 63,
        max_depth: int = 10,
        min_child_samples: int = 50,
        subsample: float = 0.85,
        colsample_bytree: float = 0.75,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        objective: str = "regression",
        y_clip_quantile: float | None = 0.995,
        calib_mode: str = "duan",
        seed: int = 42,
    ) -> None:
        super().__init__(estimator=None, y_clip_quantile=y_clip_quantile, calib_mode=calib_mode)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.objective = objective
        self.seed = seed

    def _build_base_estimator(self) -> Any:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=int(self.n_estimators),
            learning_rate=float(self.learning_rate),
            num_leaves=int(self.num_leaves),
            max_depth=int(self.max_depth),
            min_child_samples=int(self.min_child_samples),
            subsample=float(self.subsample),
            subsample_freq=1,
            colsample_bytree=float(self.colsample_bytree),
            reg_alpha=float(self.reg_alpha),
            reg_lambda=float(self.reg_lambda),
            objective=self.objective,
            random_state=int(self.seed),
            n_jobs=-1,
            verbosity=-1,
        )


class TrendResidualRegressor(RegressorMixin, BaseEstimator):
    """Linear Ridge trend + Fourier harmonics followed by an L1 HGBR on residuals."""

    def __init__(
        self,
        alpha: float = 10.0,
        harmonics: int = 2,
        trend_col_index: int = 0,
        max_iter: int = 250,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.alpha = alpha
        self.harmonics = harmonics
        self.trend_col_index = trend_col_index
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.seed = seed

    def _resolve_trend_and_array(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(X, pd.DataFrame):
            col_idx = self.trend_col_index
            for name in ("ArrivalDaysSinceStart", "days_since_start"):
                if name in X.columns:
                    col_idx = list(X.columns).index(name)
                    break
            arr = X.to_numpy(dtype="float64")
        else:
            col_idx = self.trend_col_index
            arr = _to_dense(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        t = arr[:, col_idx] if arr.shape[1] > col_idx else np.zeros(len(arr), dtype="float64")
        return arr, t

    def _design(self, t: np.ndarray) -> np.ndarray:
        cols = [np.ones(len(t), dtype="float64"), t]
        for k in range(1, max(int(self.harmonics), 0) + 1):
            cols.append(np.sin(2.0 * np.pi * k * t))
            cols.append(np.cos(2.0 * np.pi * k * t))
        return np.column_stack(cols)

    def fit(
        self, X: Any, y: Any, sample_weight: np.ndarray | None = None
    ) -> TrendResidualRegressor:
        arr, t = self._resolve_trend_and_array(X)
        yt = np.asarray(y, dtype="float64").reshape(-1)
        design = self._design(t)
        self.trend_ = Ridge(alpha=float(self.alpha), fit_intercept=False)
        _fit_with_optional_sample_weight(self.trend_, design, yt, sample_weight)
        residuals = yt - self.trend_.predict(design)
        self.residual_ = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=int(self.max_iter),
            learning_rate=float(self.learning_rate),
            max_leaf_nodes=int(self.max_leaf_nodes),
            min_samples_leaf=int(self.min_samples_leaf),
            l2_regularization=float(self.l2_regularization),
            random_state=int(self.seed),
        )
        _fit_with_optional_sample_weight(self.residual_, arr, residuals, sample_weight)
        self.n_features_in_ = int(arr.shape[1])
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["trend_", "residual_"])
        arr, t = self._resolve_trend_and_array(X)
        return np.asarray(
            self.trend_.predict(self._design(t)) + self.residual_.predict(arr), dtype="float64"
        )


# ---------------------------------------------------------------------------
# Shared Stage-2 builder for two-stage GBDT & chronological early-stopping models
# ---------------------------------------------------------------------------


def _build_gbdt_estimator(
    gbdt_type: str,
    gbdt_params: dict[str, Any] | None = None,
    *,
    objective_mode: str = "l1",
    seed: int = 42,
) -> tuple[Any, str]:
    kind = gbdt_type.lower()
    overrides = dict(gbdt_params or {})
    if kind in ("lgbm", "lightgbm"):
        from lightgbm import LGBMRegressor

        defaults: dict[str, Any] = {
            "objective": "regression_l1" if objective_mode == "l1" else "regression",
            "n_estimators": 450,
            "learning_rate": 0.04,
            "num_leaves": 45,
            "min_child_samples": 30,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": seed,
            "n_jobs": -1,
            "verbosity": -1,
        }
        defaults.update(overrides)
        return LGBMRegressor(**defaults), "native_cat"

    if kind in ("xgb", "xgboost"):
        from xgboost import XGBRegressor

        defaults = {
            "objective": "reg:absoluteerror" if objective_mode == "l1" else "reg:squarederror",
            "n_estimators": 450,
            "learning_rate": 0.04,
            "max_depth": 6,
            "min_child_weight": 20,
            "subsample": 0.85,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": seed,
            "n_jobs": -1,
        }
        if cuda_available():
            defaults["device"] = "cuda"
        defaults.update(overrides)
        return XGBRegressor(**defaults), "native_cat"

    if kind in ("cb", "catboost"):
        from catboost import CatBoostRegressor

        defaults = {
            "loss_function": "MAE" if objective_mode == "l1" else "RMSE",
            "iterations": 450,
            "depth": 6,
            "learning_rate": 0.05,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.85,
            "random_seed": seed,
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
        }
        defaults.update(overrides)
        return CatBoostRegressor(**defaults), "catboost"

    if kind == "hgbr":
        defaults = {
            "loss": "absolute_error" if objective_mode == "l1" else "squared_error",
            "max_iter": 350,
            "learning_rate": 0.05,
            "max_leaf_nodes": 45,
            "min_samples_leaf": 25,
            "categorical_features": "from_dtype",
            "random_state": seed,
        }
        defaults.update(overrides)
        return HistGradientBoostingRegressor(**defaults), "native_cat"

    raise ValueError(f"Unsupported gbdt_type {gbdt_type!r}")


class _Stage2FeatureBuilder:
    """Fold-local feature builder combining V2/source tabular prep + OTB/priors/TE."""

    def __init__(
        self,
        *,
        prep_kind: str,
        feature_contract: str = "v2",
        use_otb: bool = False,
        use_season_priors: bool = False,
        use_target_encoding: bool = False,
        te_smoothing: float = 50.0,
        booking_ledger: Any = None,
    ) -> None:
        self.prep_kind = prep_kind
        self.feature_contract = feature_contract
        self.use_otb = use_otb
        self.use_season_priors = use_season_priors
        self.use_target_encoding = use_target_encoding
        self.te_smoothing = te_smoothing
        self.booking_ledger = booking_ledger
        self.base_prep_: Any = None
        self.otb_: CausalBookingPaceTransformer | None = None
        self.priors_: SettledSeasonPriorTransformer | None = None
        self.te_: FoldSafeTargetEncoder | None = None
        self.extra_imputer_: SimpleImputer | None = None
        self.extra_cols_: list[str] = []
        self.cat_cols_: list[str] = []

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        self.base_prep_ = build_preprocessor_for_contract(
            self.prep_kind, feature_contract=self.feature_contract
        )
        base_df = self.base_prep_.fit_transform(X)
        extra_blocks: list[pd.DataFrame] = []

        if self.use_otb:
            self.otb_ = CausalBookingPaceTransformer(
                booking_ledger=self.booking_ledger, enabled=True
            )
            otb_out = self.otb_.fit_transform(X, y)
            otb_cols = [c for c in OTB_FEATURE_COLUMNS if c in otb_out.columns]
            if otb_cols:
                extra_blocks.append(otb_out[otb_cols])

        if self.use_season_priors:
            self.priors_ = SettledSeasonPriorTransformer(enabled=True)
            pri_out = self.priors_.fit_transform(X, y)
            pri_cols = [c for c in SETTLED_PRIOR_FEATURE_COLUMNS if c in pri_out.columns]
            if pri_cols:
                extra_blocks.append(pri_out[pri_cols])

        if self.use_target_encoding:
            self.te_ = FoldSafeTargetEncoder(smoothing=float(self.te_smoothing), enabled=True)
            te_out = self.te_.fit_transform(X, y)
            te_cols = [c for c in te_out.columns if "__te_" in c]
            if te_cols:
                extra_blocks.append(te_out[te_cols])

        if extra_blocks:
            extra_df = pd.concat(extra_blocks, axis=1)
            self.extra_cols_ = list(extra_df.columns)
            self.extra_imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
            imputed = self.extra_imputer_.fit_transform(extra_df.to_numpy(dtype=float))
            extra_clean = pd.DataFrame(imputed, columns=self.extra_cols_, index=base_df.index)
            merged = pd.concat([base_df, extra_clean], axis=1)
        else:
            merged = base_df

        self.cat_cols_ = (
            list(getattr(self.base_prep_, "cat_cols_", V2_CATEGORICAL_FEATURES))
            if self.feature_contract == "source"
            else list(V2_CATEGORICAL_FEATURES)
        )
        if self.prep_kind == "catboost":
            for col in self.cat_cols_:
                if col in merged.columns:
                    merged[col] = pd.Series(
                        [str(v) for v in merged[col].astype("string").fillna("Unknown").to_list()],
                        index=merged.index,
                        dtype=object,
                    )
        return merged

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        base_df = self.base_prep_.transform(X)
        if self.extra_cols_ and self.extra_imputer_ is not None:
            extra_blocks: list[pd.DataFrame] = []
            if self.otb_ is not None:
                otb_out = self.otb_.transform(X)
                cols = [c for c in OTB_FEATURE_COLUMNS if c in otb_out.columns]
                if cols:
                    extra_blocks.append(otb_out[cols])
            if self.priors_ is not None:
                pri_out = self.priors_.transform(X)
                cols = [c for c in SETTLED_PRIOR_FEATURE_COLUMNS if c in pri_out.columns]
                if cols:
                    extra_blocks.append(pri_out[cols])
            if self.te_ is not None:
                te_out = self.te_.transform(X)
                cols = [c for c in te_out.columns if "__te_" in c]
                if cols:
                    extra_blocks.append(te_out[cols])
            extra_df = pd.concat(extra_blocks, axis=1)[self.extra_cols_]
            imputed = self.extra_imputer_.transform(extra_df.to_numpy(dtype=float))
            extra_clean = pd.DataFrame(imputed, columns=self.extra_cols_, index=base_df.index)
            merged = pd.concat([base_df, extra_clean], axis=1)
        else:
            merged = base_df

        if self.prep_kind == "catboost":
            for col in self.cat_cols_:
                if col in merged.columns:
                    merged[col] = pd.Series(
                        [str(v) for v in merged[col].astype("string").fillna("Unknown").to_list()],
                        index=merged.index,
                        dtype=object,
                    )
        return merged


# ---------------------------------------------------------------------------
# Detrended GBDT, Log-Trend Detrended GBDT & Chronological Early-Stopping XGB
# ---------------------------------------------------------------------------


class DetrendedGBDTRegressor(RegressorMixin, BaseEstimator):
    """Two-stage estimator: Stage-1 winsorized Huber trend + Stage-2 residual GBDT."""

    def __init__(
        self,
        gbdt_type: str = "lgbm",
        gbdt_params: dict[str, Any] | None = None,
        huber_alpha: float = 10.0,
        huber_epsilon: float = 1.35,
        y_clip_quantile: float | None = 0.995,
        use_otb: bool = False,
        use_season_priors: bool = False,
        use_target_encoding: bool = False,
        te_smoothing: float = 50.0,
        booking_ledger: Any = None,
        recency_half_life_days: float | None = None,
        feature_contract: str = "v2",
        seed: int = 42,
    ) -> None:
        self.gbdt_type = gbdt_type
        self.gbdt_params = gbdt_params
        self.huber_alpha = huber_alpha
        self.huber_epsilon = huber_epsilon
        self.y_clip_quantile = y_clip_quantile
        self.use_otb = use_otb
        self.use_season_priors = use_season_priors
        self.use_target_encoding = use_target_encoding
        self.te_smoothing = te_smoothing
        self.booking_ledger = booking_ledger
        self.recency_half_life_days = recency_half_life_days
        self.feature_contract = feature_contract
        self.seed = seed

    def _effective_gbdt_params(self) -> dict[str, Any]:
        return dict(self.gbdt_params or {})

    def fit(self, X: pd.DataFrame, y: Any) -> DetrendedGBDTRegressor:
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        yt = np.asarray(y, dtype="float64").reshape(-1)
        weights = compute_recency_weights(frame, self.recency_half_life_days)

        s1_prep = build_preprocessor_for_contract(
            "scaled_ohe", feature_contract=self.feature_contract, min_frequency=20
        )
        X_s1 = s1_prep.fit_transform(frame)
        self.stage1_prep_ = s1_prep

        huber = HuberRegressor(
            alpha=float(self.huber_alpha),
            epsilon=float(self.huber_epsilon),
            max_iter=1000,
        )
        if self.y_clip_quantile is not None and 0.0 < float(self.y_clip_quantile) < 1.0:
            s1_est: Any = WinsorizedTargetRegressor(
                huber, upper_quantile=float(self.y_clip_quantile)
            )
        else:
            s1_est = huber
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self.stage1_est_ = _fit_with_optional_sample_weight(s1_est, X_s1, yt, weights)
            except ValueError:
                fallback = Ridge(alpha=max(float(self.huber_alpha), 1.0))
                self.stage1_est_ = _fit_with_optional_sample_weight(fallback, X_s1, yt, weights)

        residuals = yt - np.asarray(self.stage1_est_.predict(X_s1), dtype="float64")
        est2, prep_kind = _build_gbdt_estimator(
            self.gbdt_type,
            self._effective_gbdt_params(),
            objective_mode="l1",
            seed=int(self.seed),
        )
        self.stage2_builder_ = _Stage2FeatureBuilder(
            prep_kind=prep_kind,
            feature_contract=self.feature_contract,
            use_otb=self.use_otb,
            use_season_priors=self.use_season_priors,
            use_target_encoding=self.use_target_encoding,
            te_smoothing=self.te_smoothing,
            booking_ledger=self.booking_ledger,
        )
        X_s2 = self.stage2_builder_.fit_transform(frame, residuals)
        if prep_kind == "catboost":
            cat_cols = [c for c in self.stage2_builder_.cat_cols_ if c in X_s2.columns]
            est2.set_params(cat_features=cat_cols)
        self.stage2_est_ = _fit_with_optional_sample_weight(est2, X_s2, residuals, weights)
        self.n_features_in_ = int(frame.shape[1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, ["stage1_prep_", "stage1_est_", "stage2_builder_", "stage2_est_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        p1 = np.asarray(
            self.stage1_est_.predict(self.stage1_prep_.transform(frame)), dtype="float64"
        )
        p2 = np.asarray(
            self.stage2_est_.predict(self.stage2_builder_.transform(frame)), dtype="float64"
        )
        return np.clip(p1 + p2, 0.0, None)


class DetrendedXGBRegressor(DetrendedGBDTRegressor):
    """Flat-parameter preset of :class:`DetrendedGBDTRegressor` using ``XGBRegressor``."""

    def __init__(
        self,
        n_estimators: int = 450,
        learning_rate: float = 0.04,
        max_depth: int = 6,
        min_child_weight: float = 20.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.75,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        huber_alpha: float = 10.0,
        y_clip_quantile: float | None = 0.995,
        use_otb: bool = False,
        use_season_priors: bool = False,
        use_target_encoding: bool = False,
        recency_half_life_days: float | None = None,
        feature_contract: str = "v2",
        seed: int = 42,
    ) -> None:
        super().__init__(
            gbdt_type="xgb",
            gbdt_params=None,
            huber_alpha=huber_alpha,
            y_clip_quantile=y_clip_quantile,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            use_target_encoding=use_target_encoding,
            recency_half_life_days=recency_half_life_days,
            feature_contract=feature_contract,
            seed=seed,
        )
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda

    def _effective_gbdt_params(self) -> dict[str, Any]:
        return {
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "max_depth": int(self.max_depth),
            "min_child_weight": float(self.min_child_weight),
            "subsample": float(self.subsample),
            "colsample_bytree": float(self.colsample_bytree),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
        }


class DetrendedLGBMRegressor(DetrendedGBDTRegressor):
    """Flat-parameter preset of :class:`DetrendedGBDTRegressor` using ``LGBMRegressor``."""

    def __init__(
        self,
        n_estimators: int = 450,
        learning_rate: float = 0.04,
        num_leaves: int = 31,
        min_child_samples: int = 30,
        subsample: float = 0.85,
        colsample_bytree: float = 0.75,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        huber_alpha: float = 10.0,
        y_clip_quantile: float | None = 0.995,
        use_otb: bool = False,
        use_season_priors: bool = False,
        use_target_encoding: bool = False,
        recency_half_life_days: float | None = None,
        feature_contract: str = "v2",
        seed: int = 42,
    ) -> None:
        super().__init__(
            gbdt_type="lgbm",
            gbdt_params=None,
            huber_alpha=huber_alpha,
            y_clip_quantile=y_clip_quantile,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            use_target_encoding=use_target_encoding,
            recency_half_life_days=recency_half_life_days,
            feature_contract=feature_contract,
            seed=seed,
        )
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda

    def _effective_gbdt_params(self) -> dict[str, Any]:
        return {
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "num_leaves": int(self.num_leaves),
            "min_child_samples": int(self.min_child_samples),
            "subsample": float(self.subsample),
            "colsample_bytree": float(self.colsample_bytree),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
        }


def _stage1_cat_matrix(
    frame: pd.DataFrame,
    cols: list[str],
    ohe: Any | None = None,
) -> tuple[np.ndarray, Any]:
    if not cols:
        return np.empty((len(frame), 0), dtype="float64"), None
    norm = pd.DataFrame(index=frame.index)
    for col in cols:
        s = frame[col].astype("string").str.strip().fillna("__MISSING__")
        norm[col] = s.replace({"": "__MISSING__", "NULL": "__MISSING__"}).astype("object")
    if ohe is None:
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)
        return ohe.fit_transform(norm), ohe
    return ohe.transform(norm), ohe


def _fit_mae_multiplicative_scale(y_true: np.ndarray, raw_pred: np.ndarray) -> float:
    valid = np.isfinite(y_true) & np.isfinite(raw_pred) & (raw_pred > 0.0)
    if not valid.any():
        return 1.0
    yt = y_true[valid]
    rp = raw_pred[valid]
    res = minimize_scalar(
        lambda c: float(np.mean(np.abs(yt - c * rp))),
        bounds=(0.85, 1.15),
        method="bounded",
    )
    if res.success and np.isfinite(res.x):
        return float(np.clip(res.x, 0.85, 1.15))
    return 1.0


class LogTrendDetrendedRegressor(RegressorMixin, BaseEstimator):
    """Multiplicative YoY inflation detrending + Stage-2 GBDT on log residuals."""

    def __init__(
        self,
        gbdt_type: str = "xgb",
        gbdt_params: dict[str, Any] | None = None,
        trend_alpha: float = 5.0,
        max_annual_log_slope: float = 0.25,
        harmonics: int = 3,
        y_clip_quantile: float | None = 0.995,
        use_otb: bool = False,
        use_season_priors: bool = False,
        use_target_encoding: bool = False,
        te_smoothing: float = 50.0,
        booking_ledger: Any = None,
        recency_half_life_days: float | None = None,
        feature_contract: str = "v2",
        seed: int = 42,
    ) -> None:
        self.gbdt_type = gbdt_type
        self.gbdt_params = gbdt_params
        self.trend_alpha = trend_alpha
        self.max_annual_log_slope = max_annual_log_slope
        self.harmonics = harmonics
        self.y_clip_quantile = y_clip_quantile
        self.use_otb = use_otb
        self.use_season_priors = use_season_priors
        self.use_target_encoding = use_target_encoding
        self.te_smoothing = te_smoothing
        self.booking_ledger = booking_ledger
        self.recency_half_life_days = recency_half_life_days
        self.feature_contract = feature_contract
        self.seed = seed

    def _effective_gbdt_params(self) -> dict[str, Any]:
        return dict(self.gbdt_params or {})

    def _build_stage1_design(self, frame: pd.DataFrame, *, fit: bool) -> np.ndarray:
        arrival = arrival_dates_from_features(frame)
        if fit:
            self.trend_origin_ = (
                pd.Timestamp(arrival.min())
                if arrival is not None and arrival.notna().any()
                else None
            )
            self.stage1_cat_cols_ = [
                c for c in ("ReservedRoomType", "MarketSegment", "Meal") if c in frame.columns
            ]
        if arrival is not None and self.trend_origin_ is not None:
            years = (arrival - self.trend_origin_).dt.days.to_numpy(dtype="float64") / 365.25
            doy = arrival.dt.day_of_year.to_numpy(dtype="float64")
        else:
            years = np.zeros(len(frame), dtype="float64")
            doy = np.ones(len(frame), dtype="float64")

        cols = [years]
        for k in range(1, max(int(self.harmonics), 0) + 1):
            cols.append(np.sin(2.0 * np.pi * k * doy / 366.0))
            cols.append(np.cos(2.0 * np.pi * k * doy / 366.0))
        num_design = np.column_stack(cols)
        if fit:
            cat_mat, ohe = _stage1_cat_matrix(frame, self.stage1_cat_cols_, ohe=None)
            self.stage1_ohe_ = ohe
        else:
            cat_mat, _ = _stage1_cat_matrix(
                frame, self.stage1_cat_cols_, ohe=self.stage1_ohe_
            )
        if cat_mat.shape[1]:
            return np.hstack([num_design, cat_mat])
        return num_design

    def fit(self, X: pd.DataFrame, y: Any) -> LogTrendDetrendedRegressor:
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        yt = np.asarray(y, dtype="float64").reshape(-1)
        finite = np.isfinite(yt)
        q = self.y_clip_quantile
        self.upper_bound_ = (
            float(np.quantile(yt[finite], float(q)))
            if (q is not None and 0.0 < float(q) < 1.0 and finite.any())
            else np.inf
        )
        y_clip = np.clip(yt, None, self.upper_bound_) if np.isfinite(self.upper_bound_) else yt
        y_log = np.log1p(np.clip(y_clip, 0.0, None))

        Z_tr = self._build_stage1_design(frame, fit=True)
        weights = compute_recency_weights(frame, self.recency_half_life_days)
        s1: Any = HuberRegressor(alpha=float(self.trend_alpha), max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _fit_with_optional_sample_weight(s1, Z_tr, y_log, weights)
            except ValueError:
                s1 = Ridge(alpha=max(float(self.trend_alpha), 1.0))
                _fit_with_optional_sample_weight(s1, Z_tr, y_log, weights)
        slope_cap = max(float(self.max_annual_log_slope), 0.0)
        if hasattr(s1, "coef_") and len(s1.coef_) > 0:
            s1.coef_[0] = float(np.clip(s1.coef_[0], -slope_cap, slope_cap))
        self.stage1_ = s1

        log_trend_tr = np.asarray(self.stage1_.predict(Z_tr), dtype="float64")
        log_resid_tr = y_log - log_trend_tr

        est2, prep_kind = _build_gbdt_estimator(
            self.gbdt_type,
            self._effective_gbdt_params(),
            objective_mode="l1",
            seed=int(self.seed),
        )
        self.stage2_builder_ = _Stage2FeatureBuilder(
            prep_kind=prep_kind,
            feature_contract=self.feature_contract,
            use_otb=self.use_otb,
            use_season_priors=self.use_season_priors,
            use_target_encoding=self.use_target_encoding,
            te_smoothing=self.te_smoothing,
            booking_ledger=self.booking_ledger,
        )
        X_s2 = self.stage2_builder_.fit_transform(frame, log_resid_tr)
        if prep_kind == "catboost":
            cat_cols = [c for c in self.stage2_builder_.cat_cols_ if c in X_s2.columns]
            est2.set_params(cat_features=cat_cols)
        self.stage2_est_ = _fit_with_optional_sample_weight(est2, X_s2, log_resid_tr, weights)

        resid_pred_tr = np.asarray(self.stage2_est_.predict(X_s2), dtype="float64")
        raw_pred_tr = np.expm1(np.clip(log_trend_tr + resid_pred_tr, -20.0, 20.0))
        self.calib_scale_ = _fit_mae_multiplicative_scale(y_clip, raw_pred_tr)
        self.n_features_in_ = int(frame.shape[1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, ["stage1_", "stage2_builder_", "stage2_est_", "calib_scale_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        Z = self._build_stage1_design(frame, fit=False)
        log_trend = np.asarray(self.stage1_.predict(Z), dtype="float64")
        resid_pred = np.asarray(
            self.stage2_est_.predict(self.stage2_builder_.transform(frame)), dtype="float64"
        )
        raw = np.expm1(np.clip(log_trend + resid_pred, -20.0, 20.0))
        return np.clip(float(self.calib_scale_) * raw, 0.0, None)


class LogTrendXGBRegressor(LogTrendDetrendedRegressor):
    """Flat-parameter preset of :class:`LogTrendDetrendedRegressor` using ``XGBRegressor``."""

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.04,
        max_depth: int = 6,
        min_child_weight: float = 20.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.75,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        trend_alpha: float = 5.0,
        max_annual_log_slope: float = 0.25,
        use_otb: bool = False,
        use_season_priors: bool = False,
        recency_half_life_days: float | None = None,
        feature_contract: str = "v2",
        seed: int = 42,
    ) -> None:
        super().__init__(
            gbdt_type="xgb",
            gbdt_params=None,
            trend_alpha=trend_alpha,
            max_annual_log_slope=max_annual_log_slope,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            recency_half_life_days=recency_half_life_days,
            feature_contract=feature_contract,
            seed=seed,
        )
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda

    def _effective_gbdt_params(self) -> dict[str, Any]:
        return {
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "max_depth": int(self.max_depth),
            "min_child_weight": float(self.min_child_weight),
            "subsample": float(self.subsample),
            "colsample_bytree": float(self.colsample_bytree),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
        }


class LogTrendLGBMRegressor(LogTrendDetrendedRegressor):
    """Flat-parameter preset of :class:`LogTrendDetrendedRegressor` using ``LGBMRegressor``."""

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.04,
        num_leaves: int = 45,
        min_child_samples: int = 30,
        subsample: float = 0.85,
        colsample_bytree: float = 0.75,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        trend_alpha: float = 5.0,
        max_annual_log_slope: float = 0.25,
        use_otb: bool = False,
        use_season_priors: bool = False,
        recency_half_life_days: float | None = None,
        feature_contract: str = "v2",
        seed: int = 42,
    ) -> None:
        super().__init__(
            gbdt_type="lgbm",
            gbdt_params=None,
            trend_alpha=trend_alpha,
            max_annual_log_slope=max_annual_log_slope,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            recency_half_life_days=recency_half_life_days,
            feature_contract=feature_contract,
            seed=seed,
        )
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda

    def _effective_gbdt_params(self) -> dict[str, Any]:
        return {
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "num_leaves": int(self.num_leaves),
            "min_child_samples": int(self.min_child_samples),
            "subsample": float(self.subsample),
            "colsample_bytree": float(self.colsample_bytree),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
        }


class LogTrendCatBoostRegressor(LogTrendDetrendedRegressor):
    """Flat-parameter preset of :class:`LogTrendDetrendedRegressor` using ``CatBoostRegressor``."""

    def __init__(
        self,
        iterations: int = 500,
        learning_rate: float = 0.05,
        depth: int = 6,
        l2_leaf_reg: float = 8.0,
        subsample: float = 0.85,
        trend_alpha: float = 5.0,
        max_annual_log_slope: float = 0.25,
        use_otb: bool = False,
        use_season_priors: bool = False,
        recency_half_life_days: float | None = None,
        feature_contract: str = "v2",
        seed: int = 42,
    ) -> None:
        super().__init__(
            gbdt_type="catboost",
            gbdt_params=None,
            trend_alpha=trend_alpha,
            max_annual_log_slope=max_annual_log_slope,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            recency_half_life_days=recency_half_life_days,
            feature_contract=feature_contract,
            seed=seed,
        )
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.subsample = subsample

    def _effective_gbdt_params(self) -> dict[str, Any]:
        return {
            "iterations": int(self.iterations),
            "learning_rate": float(self.learning_rate),
            "depth": int(self.depth),
            "l2_leaf_reg": float(self.l2_leaf_reg),
            "bootstrap_type": "Bernoulli",
            "subsample": float(self.subsample),
        }


class ChronologicalEarlyStoppingXGB(RegressorMixin, BaseEstimator):
    """XGBoost wrapper with chronological group-disjoint early stopping inside ``fit``."""

    def __init__(
        self,
        n_estimators: int = 800,
        learning_rate: float = 0.04,
        max_depth: int = 5,
        min_child_weight: float = 20.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.65,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        val_fraction: float = 0.15,
        early_stopping_rounds: int = 40,
        log_target: bool = False,
        y_clip_quantile: float | None = None,
        refit_full: bool = True,
        use_otb: bool = False,
        use_season_priors: bool = False,
        use_target_encoding: bool = False,
        booking_ledger: Any = None,
        grouping_mode: str = "v2",
        feature_contract: str = "v2",
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.val_fraction = val_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.log_target = log_target
        self.y_clip_quantile = y_clip_quantile
        self.refit_full = refit_full
        self.use_otb = use_otb
        self.use_season_priors = use_season_priors
        self.use_target_encoding = use_target_encoding
        self.booking_ledger = booking_ledger
        self.grouping_mode = grouping_mode
        self.feature_contract = feature_contract
        self.seed = seed

    def _resolved_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "max_depth": int(self.max_depth),
            "min_child_weight": float(self.min_child_weight),
            "subsample": float(self.subsample),
            "colsample_bytree": float(self.colsample_bytree),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
            "tree_method": "hist",
            "objective": "reg:squarederror",
            "enable_categorical": True,
            "n_jobs": -1,
            "random_state": int(self.seed),
        }
        if cuda_available():
            params["device"] = "cuda"
        return params

    def _inner_split(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n_rows = len(frame)
        if n_rows < 25:
            return np.arange(n_rows), np.empty(0, dtype=int)
        groups = near_duplicate_groups(frame, grouping_mode=self.grouping_mode)
        dates = booking_dates_from_features(frame)
        if dates is None:
            dates = arrival_dates_from_features(frame)
        chk = checkout_dates_from_features(frame)
        if dates is not None and dates.notna().all():
            try:
                tr_idx, va_idx = chronological_holdout_indices(
                    dates, groups, test_size=float(self.val_fraction), checkout_dates=chk
                )
                if len(tr_idx) >= 15 and len(va_idx) >= 8:
                    return tr_idx, va_idx
            except ValueError:
                pass
            # Retry without strict checkout embargo if training window is shorter than stay length
            try:
                tr_idx, va_idx = chronological_holdout_indices(
                    dates, groups, test_size=float(self.val_fraction), checkout_dates=None
                )
                if len(tr_idx) >= 15 and len(va_idx) >= 8:
                    return tr_idx, va_idx
            except ValueError:
                pass
        return np.arange(n_rows), np.empty(0, dtype=int)

    def _prep_builder(self) -> _Stage2FeatureBuilder:
        return _Stage2FeatureBuilder(
            prep_kind="native_cat",
            feature_contract=self.feature_contract,
            use_otb=self.use_otb,
            use_season_priors=self.use_season_priors,
            use_target_encoding=self.use_target_encoding,
            booking_ledger=self.booking_ledger,
        )

    def _transform_target(self, yt: np.ndarray, upper_bound: float) -> np.ndarray:
        clipped = np.clip(yt, None, upper_bound) if np.isfinite(upper_bound) else yt
        if self.log_target:
            return np.log1p(np.clip(clipped, 0.0, None))
        return clipped

    def fit(self, X: pd.DataFrame, y: Any) -> ChronologicalEarlyStoppingXGB:
        from xgboost import XGBRegressor

        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        yt = np.asarray(y, dtype="float64").reshape(-1)
        base_params = self._resolved_params()
        tr_pos, va_pos = self._inner_split(frame)

        clip_q = self.y_clip_quantile
        has_clip = clip_q is not None and 0.0 < float(clip_q) < 1.0
        es_builder = None
        es_model = None

        if len(va_pos) >= 8:
            y_tr_raw = yt[tr_pos]
            fin = np.isfinite(y_tr_raw)
            tr_upper = (
                float(np.quantile(y_tr_raw[fin], float(clip_q)))
                if (has_clip and fin.any())
                else np.inf
            )
            y_tr = self._transform_target(y_tr_raw, tr_upper)
            y_va = np.log1p(np.clip(yt[va_pos], 0.0, None)) if self.log_target else yt[va_pos]

            es_builder = self._prep_builder()
            X_tr_proc = es_builder.fit_transform(frame.iloc[tr_pos], y_tr)
            X_va_proc = es_builder.transform(frame.iloc[va_pos])
            es_model = XGBRegressor(
                **base_params,
                early_stopping_rounds=int(self.early_stopping_rounds),
                eval_metric="rmse",
            )
            es_model.fit(X_tr_proc, y_tr, eval_set=[(X_va_proc, y_va)], verbose=False)
            best_iter = getattr(es_model, "best_iteration", None)
            self.best_iteration_ = (
                int(best_iter)
                if best_iter is not None
                else int(base_params["n_estimators"]) - 1
            )
        else:
            self.best_iteration_ = int(base_params["n_estimators"]) - 1

        if self.refit_full or es_model is None or es_builder is None:
            fin_full = np.isfinite(yt)
            self.clip_upper_ = (
                float(np.quantile(yt[fin_full], float(clip_q)))
                if (has_clip and fin_full.any())
                else np.inf
            )
            y_full = self._transform_target(yt, self.clip_upper_)
            full_n = (
                max(15, int(round((self.best_iteration_ + 1) * 1.1)))
                if es_model is not None
                else int(base_params["n_estimators"])
            )
            self.builder_ = self._prep_builder()
            X_full_proc = self.builder_.fit_transform(frame, y_full)
            full_params = dict(base_params)
            full_params["n_estimators"] = full_n
            self.model_ = XGBRegressor(**full_params).fit(X_full_proc, y_full)
        else:
            self.clip_upper_ = np.inf
            self.builder_ = es_builder
            self.model_ = es_model

        self.n_features_in_ = int(frame.shape[1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, ["builder_", "model_", "best_iteration_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        Xp = self.builder_.transform(frame)
        pred = np.asarray(self.model_.predict(Xp), dtype="float64")
        if self.log_target:
            pred = np.expm1(np.clip(pred, -20.0, 20.0))
        return np.clip(pred, 0.0, None)


__all__ = [
    "ChronologicalEarlyStoppingXGB",
    "DetrendedGBDTRegressor",
    "DetrendedLGBMRegressor",
    "DetrendedXGBRegressor",
    "LogLGBMRegressor",
    "LogTargetRegressor",
    "LogTrendCatBoostRegressor",
    "LogTrendDetrendedRegressor",
    "LogTrendLGBMRegressor",
    "LogTrendXGBRegressor",
    "LogXGBRegressor",
    "RecencyWeightedPipeline",
    "TrendResidualRegressor",
    "WinsorizedTargetRegressor",
    "cuda_available",
    "safe_clone",
]
