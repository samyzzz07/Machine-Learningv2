"""Compatibility estimator and ensemble classes for imported MLflow regression pickles.

Provides the fitted-inference definitions referenced under
``hotel_booking.regression.runner`` by the saved ensemble pipelines
(``StackingRegressor``, ``VotingRegressor``, ``MedianVotingRegressor``,
``TrimmedMeanVotingRegressor``, ``WeightedBlending``).
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

SEED = 42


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


def _predict_ensemble_matrix(fitted_estimators: list[tuple[str, Any]], X: Any) -> np.ndarray:
    return np.column_stack(
        [np.asarray(est.predict(X), dtype="float64") for _, est in fitted_estimators]
    )


class WinsorizedTargetRegressor(RegressorMixin, BaseEstimator):
    """Clip extreme training-fold target values inside ``fit`` before fitting."""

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
            clone(self.estimator), X, y_clipped, sample_weight
        )
        if hasattr(X, "shape") and len(X.shape) > 1:
            self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return np.asarray(self.estimator_.predict(X), dtype="float64")


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit any regressor on ``log1p(y)`` with fold-local clipping & calibration."""

    def __init__(
        self,
        estimator: Any = None,
        y_clip_quantile: float | None = 0.995,
        calib_mode: str = "median",
    ) -> None:
        self.estimator = estimator
        self.y_clip_quantile = y_clip_quantile
        self.calib_mode = calib_mode

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: np.ndarray | None = None,
    ) -> LogTargetRegressor:
        if self.estimator is None:
            raise ValueError("LogTargetRegressor requires an estimator instance.")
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
        self.estimator_ = _fit_with_optional_sample_weight(
            clone(self.estimator), X, y_log, sample_weight
        )
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        self.scale_ = _fit_log_calibration(y_clip, y_log, pred_log, self.calib_mode)
        if hasattr(X, "shape") and len(X.shape) > 1:
            self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimator_", "scale_"])
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        return _invert_log_prediction(pred_log, self.calib_mode, self.scale_)


class DetrendedGBDTRegressor(RegressorMixin, BaseEstimator):
    """Two-stage raw-frame estimator: Stage-1 linear trend + Stage-2 residual GBDT."""

    # Class-level defaults for older pickles missing newer __init__ attributes
    numeric_cols: Any = None
    categorical_cols: Any = None
    stage1_estimator: Any = None
    stage2_estimator: Any = None
    stage2_name: str = "XGBRegressor"
    include_interactions: bool = True
    use_otb: bool = True
    use_season_priors: bool = True
    booking_ledger: Any = None
    recency_half_life_days: float | None = None
    use_target_encoding_stage1: bool = False
    use_target_encoding_stage2: bool = False
    te_smoothing: float = 50.0
    y_clip_quantile: float | None = 0.995

    def __init__(
        self,
        numeric_cols: list[str] | tuple[str, ...] | None = None,
        categorical_cols: list[str] | tuple[str, ...] | None = None,
        stage1_estimator: Any = None,
        stage2_estimator: Any = None,
        stage2_name: str = "XGBRegressor",
        include_interactions: bool = True,
        use_otb: bool = True,
        use_season_priors: bool = True,
        booking_ledger: Any = None,
        recency_half_life_days: float | None = None,
        use_target_encoding_stage1: bool = False,
        use_target_encoding_stage2: bool = False,
        te_smoothing: float = 50.0,
        y_clip_quantile: float | None = 0.995,
    ) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.stage1_estimator = stage1_estimator
        self.stage2_estimator = stage2_estimator
        self.stage2_name = stage2_name
        self.include_interactions = include_interactions
        self.use_otb = use_otb
        self.use_season_priors = use_season_priors
        self.booking_ledger = booking_ledger
        self.recency_half_life_days = recency_half_life_days
        self.use_target_encoding_stage1 = use_target_encoding_stage1
        self.use_target_encoding_stage2 = use_target_encoding_stage2
        self.te_smoothing = te_smoothing
        self.y_clip_quantile = y_clip_quantile

    def fit(self, X: Any, y: Any = None) -> DetrendedGBDTRegressor:
        raise NotImplementedError("Compatibility inference stub — load a fitted artifact.")

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "stage1_") or not hasattr(self, "stage2_"):
            raise RuntimeError("DetrendedGBDTRegressor is not fitted")
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        p1 = np.asarray(self.stage1_.predict(frame), dtype="float64")
        p2 = np.asarray(self.stage2_.predict(frame), dtype="float64")
        return p1 + p2


class WeightedAverageRegressor(RegressorMixin, BaseEstimator):
    """Weighted average ensemble over fitted base regressors."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        weights: list[float] | np.ndarray | None = None,
    ) -> None:
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: Any, y: Any = None) -> WeightedAverageRegressor:
        raise NotImplementedError("Compatibility inference stub — load a fitted artifact.")

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "estimators_"):
            raise RuntimeError("WeightedAverageRegressor is not fitted")
        preds = _predict_ensemble_matrix(self.estimators_, X)
        weights = np.asarray(
            getattr(self, "weights_", self.weights) or np.full(preds.shape[1], 1.0 / preds.shape[1]),
            dtype="float64",
        )
        return preds @ (weights / weights.sum())


class _ForwardChainingOOFStacking(BaseEstimator, RegressorMixin):
    """Stacking wrapper fitted with forward-chaining OOF meta-features."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        final_estimator: Any = None,
        *,
        n_splits: int = 5,
        seed: int = SEED,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.n_splits = n_splits
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def fit(self, X: Any, y: Any = None) -> _ForwardChainingOOFStacking:
        raise NotImplementedError("Compatibility inference stub — load a fitted artifact.")

    def predict(self, X: Any) -> np.ndarray:
        if getattr(self, "estimators_", None) is None:
            raise RuntimeError("_ForwardChainingOOFStacking is not fitted")
        base_preds = _predict_ensemble_matrix(self.estimators_, X)
        if getattr(self, "final_estimator_", None) is None:
            return np.mean(base_preds, axis=1)
        return np.asarray(self.final_estimator_.predict(base_preds), dtype="float64")


class L1SimplexBlender(BaseEstimator, RegressorMixin):
    """L1-simplex weighted blending ensemble."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        *,
        n_splits: int = 5,
        seed: int = SEED,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.n_splits = n_splits
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def fit(self, X: Any, y: Any = None) -> L1SimplexBlender:
        raise NotImplementedError("Compatibility inference stub — load a fitted artifact.")

    def predict(self, X: Any) -> np.ndarray:
        if getattr(self, "estimators_", None) is None:
            raise RuntimeError("L1SimplexBlender is not fitted")
        base_preds = _predict_ensemble_matrix(self.estimators_, X)
        return base_preds @ np.asarray(self.weights_, dtype="float64")


class ShrunkL1SimplexBlender(RegressorMixin, BaseEstimator):
    """Shrunk L1-simplex weighted blending ensemble."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        *,
        n_splits: int = 5,
        shrinkage: float = 5.0,
        min_oof_rows: int = 15_000,
        seed: int = SEED,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.n_splits = n_splits
        self.shrinkage = shrinkage
        self.min_oof_rows = min_oof_rows
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def fit(self, X: Any, y: Any = None) -> ShrunkL1SimplexBlender:
        raise NotImplementedError("Compatibility inference stub — load a fitted artifact.")

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "estimators_") or not hasattr(self, "weights_"):
            raise RuntimeError("ShrunkL1SimplexBlender is not fitted")
        base_preds = _predict_ensemble_matrix(self.estimators_, X)
        return base_preds @ np.asarray(self.weights_, dtype="float64")


class MedianVotingRegressor(RegressorMixin, BaseEstimator):
    """Pointwise median ensemble over diverse fitted estimators."""

    def __init__(self, estimators: list[tuple[str, Any]] | None = None) -> None:
        self.estimators = estimators

    def fit(self, X: Any, y: Any = None) -> MedianVotingRegressor:
        raise NotImplementedError("Compatibility inference stub — load a fitted artifact.")

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "estimators_"):
            raise RuntimeError("MedianVotingRegressor is not fitted")
        return np.median(_predict_ensemble_matrix(self.estimators_, X), axis=1)


class TrimmedMeanVotingRegressor(RegressorMixin, BaseEstimator):
    """Row-wise trimmed mean ensemble over diverse fitted estimators."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        trim_count: int = 1,
    ) -> None:
        self.estimators = estimators
        self.trim_count = trim_count

    def fit(self, X: Any, y: Any = None) -> TrimmedMeanVotingRegressor:
        raise NotImplementedError("Compatibility inference stub — load a fitted artifact.")

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "estimators_"):
            raise RuntimeError("TrimmedMeanVotingRegressor is not fitted")
        preds = np.sort(_predict_ensemble_matrix(self.estimators_, X), axis=1)
        trim = int(self.trim_count)
        if trim > 0 and preds.shape[1] > 2 * trim:
            return np.mean(preds[:, trim:-trim], axis=1)
        return np.median(preds, axis=1)
