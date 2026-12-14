"""Migrated regression ensembles, OOF stacking/L1 blenders, and holdout diagnostics."""

from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog, minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.utils.validation import check_is_fitted

from hotel_booking.leakage.guards import (
    arrival_dates_from_features,
    assert_disjoint_splits,
    booking_dates_from_features,
    checkout_dates_from_features,
    get_cv_splitter,
    near_duplicate_groups,
)
from hotel_booking.regression.models_v2.wrappers import safe_clone


def _fit_ensemble_members(
    estimators: list[tuple[str, Any]] | None,
    X: Any,
    y: Any,
    cls_name: str,
) -> list[tuple[str, Any]]:
    if not estimators:
        raise ValueError(f"{cls_name} requires at least one estimator.")
    return [(name, safe_clone(est).fit(X, y)) for name, est in estimators]


def _predict_ensemble_matrix(
    fitted_estimators: list[tuple[str, Any]],
    X: Any,
) -> np.ndarray:
    return np.column_stack(
        [np.asarray(est.predict(X), dtype="float64") for _, est in fitted_estimators]
    )


def _n_features(X: Any, fallback: int) -> int:
    if hasattr(X, "shape") and len(X.shape) > 1:
        return int(X.shape[1])
    return int(fallback)


def _target_crc32(target: np.ndarray) -> int:
    return int(zlib.crc32(np.ascontiguousarray(target, dtype="float64").tobytes()))


def _compute_inner_oof(
    estimators: list[tuple[str, Any]],
    X: Any,
    y: Any,
    *,
    cv_mode: str = "kfold",
    n_splits: int = 4,
    grouping_mode: str = "v2",
    min_train_checkout_days: int = 0,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly fold-isolated inner OOF predictions over *(X, y)*."""
    n_rows = len(y)
    target = np.asarray(y, dtype="float64").reshape(-1)
    matrix = np.full((n_rows, len(estimators)), np.nan, dtype="float64")

    if isinstance(X, pd.DataFrame):
        group_arr: np.ndarray | None = (
            np.asarray(groups)
            if (groups is not None and len(groups) == len(X))
            else near_duplicate_groups(X, grouping_mode=grouping_mode)
        )
        book_dates = booking_dates_from_features(X)
        chk_dates = checkout_dates_from_features(X)
    else:
        group_arr = np.asarray(groups) if (groups is not None and len(groups) == n_rows) else None
        book_dates = None
        chk_dates = None

    eff_mode = cv_mode
    if eff_mode == "forward_chaining" and book_dates is None:
        eff_mode = "group_kfold" if group_arr is not None else "kfold"
    if eff_mode == "group_kfold" and group_arr is not None:
        n_unique = int(len(np.unique(group_arr)))
        if n_unique < 2:
            eff_mode = "kfold"
        else:
            k_splits = min(int(n_splits), n_unique)
            splitter = get_cv_splitter("group_kfold", n_splits=k_splits, seed=seed)
    if eff_mode == "forward_chaining":
        splitter = get_cv_splitter(
            "forward_chaining",
            n_splits=min(int(n_splits), max(2, n_rows // 10)),
            dates=book_dates,
            checkout_dates=chk_dates,
            min_train_checkout_days=min_train_checkout_days,
            seed=seed,
        )
    elif eff_mode == "kfold":
        k_splits = min(int(n_splits), max(2, n_rows))
        splitter = get_cv_splitter("kfold", n_splits=k_splits, seed=seed)

    enforce_group = eff_mode in ("group_kfold", "forward_chaining") and group_arr is not None
    split_iter = (
        splitter.split(X, target, group_arr)
        if eff_mode in ("group_kfold", "forward_chaining")
        else splitter.split(X, target)
    )
    for tr_idx, va_idx in split_iter:
        if len(tr_idx) < 4 or len(va_idx) == 0:
            continue
        if enforce_group and group_arr is not None:
            assert_disjoint_splits(
                group_arr[tr_idx],
                group_arr[va_idx],
                label_a="inner_oof_train",
                label_b="inner_oof_val",
            )
        X_tr = X.iloc[tr_idx] if hasattr(X, "iloc") else X[tr_idx]
        X_va = X.iloc[va_idx] if hasattr(X, "iloc") else X[va_idx]
        y_tr = y.iloc[tr_idx] if hasattr(y, "iloc") else target[tr_idx]
        for j, (_, est) in enumerate(estimators):
            fitted = safe_clone(est).fit(X_tr, y_tr)
            matrix[va_idx, j] = np.asarray(fitted.predict(X_va), dtype="float64")

    valid = np.isfinite(matrix).all(axis=1) & np.isfinite(target)
    return matrix, valid


def _resolve_oof(
    estimators: list[tuple[str, Any]],
    X: Any,
    y: Any,
    *,
    cv_mode: str,
    n_splits: int,
    grouping_mode: str,
    min_train_checkout_days: int,
    seed: int,
    groups: Any,
    oof_matrix: Any,
    oof_valid_mask: Any,
    oof_target_crc: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    target = np.asarray(y, dtype="float64").reshape(-1)
    if (
        oof_matrix is not None
        and np.asarray(oof_matrix).shape == (len(target), len(estimators))
        and (oof_target_crc is None or _target_crc32(target) == int(oof_target_crc))
    ):
        mat = np.asarray(oof_matrix, dtype="float64")
        if oof_valid_mask is not None and len(oof_valid_mask) == len(target):
            valid = np.asarray(oof_valid_mask, dtype=bool)
        else:
            valid = np.isfinite(mat).all(axis=1) & np.isfinite(target)
        return mat, valid
    return _compute_inner_oof(
        estimators,
        X,
        y,
        cv_mode=cv_mode,
        n_splits=n_splits,
        grouping_mode=grouping_mode,
        min_train_checkout_days=min_train_checkout_days,
        seed=seed,
        groups=groups,
    )


class WeightedAverageRegressor(RegressorMixin, BaseEstimator):
    """Non-negative normalized weighted average over base regressors."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        weights: list[float] | np.ndarray | None = None,
    ) -> None:
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: Any, y: Any) -> WeightedAverageRegressor:
        self.estimators_ = _fit_ensemble_members(
            self.estimators, X, y, "WeightedAverageRegressor"
        )
        n = len(self.estimators_)
        if self.weights is None:
            w = np.full(n, 1.0 / n, dtype="float64")
        else:
            w = np.asarray(self.weights, dtype="float64")
            if len(w) != n:
                raise ValueError(f"Expected {n} weights, got {len(w)}.")
            total = float(np.sum(w))
            if total <= 0.0:
                raise ValueError("Ensemble weights must have positive sum.")
            w = w / total
        self.weights_ = w
        self.n_features_in_ = _n_features(X, n)
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimators_", "weights_"])
        preds = _predict_ensemble_matrix(self.estimators_, X)
        return preds @ self.weights_


class MedianVotingRegressor(RegressorMixin, BaseEstimator):
    """Pointwise median ensemble over diverse fitted estimators."""

    def __init__(self, estimators: list[tuple[str, Any]] | None = None) -> None:
        self.estimators = estimators

    @classmethod
    def from_fitted(
        cls,
        fitted_estimators: list[tuple[str, Any]],
        n_features_in: int = 0,
    ) -> MedianVotingRegressor:
        inst = cls(estimators=[(name, safe_clone(est)) for name, est in fitted_estimators])
        inst.estimators_ = [(name, est) for name, est in fitted_estimators]
        inst.n_features_in_ = int(n_features_in)
        return inst

    def fit(self, X: Any, y: Any) -> MedianVotingRegressor:
        self.estimators_ = _fit_ensemble_members(
            self.estimators, X, y, "MedianVotingRegressor"
        )
        self.n_features_in_ = _n_features(X, len(self.estimators_))
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        return np.median(_predict_ensemble_matrix(self.estimators_, X), axis=1)


class TrimmedMeanVotingRegressor(RegressorMixin, BaseEstimator):
    """Row-wise trimmed mean ensemble dropping ``trim_count`` tails per sample."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        trim_count: int = 1,
    ) -> None:
        self.estimators = estimators
        self.trim_count = trim_count

    @classmethod
    def from_fitted(
        cls,
        fitted_estimators: list[tuple[str, Any]],
        n_features_in: int = 0,
        trim_count: int = 1,
    ) -> TrimmedMeanVotingRegressor:
        inst = cls(
            estimators=[(name, safe_clone(est)) for name, est in fitted_estimators],
            trim_count=trim_count,
        )
        inst.estimators_ = [(name, est) for name, est in fitted_estimators]
        inst.n_features_in_ = int(n_features_in)
        return inst

    def fit(self, X: Any, y: Any) -> TrimmedMeanVotingRegressor:
        self.estimators_ = _fit_ensemble_members(
            self.estimators, X, y, "TrimmedMeanVotingRegressor"
        )
        self.n_features_in_ = _n_features(X, len(self.estimators_))
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        preds = np.sort(_predict_ensemble_matrix(self.estimators_, X), axis=1)
        trim = int(self.trim_count)
        if trim > 0 and preds.shape[1] > 2 * trim:
            return np.mean(preds[:, trim:-trim], axis=1)
        return np.mean(preds, axis=1)


class OOFStackingRegressor(RegressorMixin, BaseEstimator):
    """Fold-isolated out-of-fold stacking regressor (supports KFold & ForwardChaining)."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        meta_estimator: Any = None,
        *,
        cv_mode: str = "kfold",
        n_splits: int = 4,
        grouping_mode: str = "v2",
        min_train_checkout_days: int = 0,
        seed: int = 42,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.meta_estimator = meta_estimator
        self.cv_mode = cv_mode
        self.n_splits = n_splits
        self.grouping_mode = grouping_mode
        self.min_train_checkout_days = min_train_checkout_days
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def fit(self, X: Any, y: Any) -> OOFStackingRegressor:
        if not self.estimators:
            raise ValueError("OOFStackingRegressor requires at least one estimator.")
        target = np.asarray(y, dtype="float64").reshape(-1)
        matrix, valid = _resolve_oof(
            self.estimators,
            X,
            y,
            cv_mode=self.cv_mode,
            n_splits=self.n_splits,
            grouping_mode=self.grouping_mode,
            min_train_checkout_days=self.min_train_checkout_days,
            seed=self.seed,
            groups=self.groups,
            oof_matrix=self.oof_matrix,
            oof_valid_mask=self.oof_valid_mask,
            oof_target_crc=self.oof_target_crc,
        )
        self.oof_valid_rows_ = int(valid.sum())
        if self.oof_valid_rows_ >= 2:
            meta = (
                safe_clone(self.meta_estimator)
                if self.meta_estimator is not None
                else Ridge(alpha=100.0, positive=True, random_state=self.seed)
            )
            self.meta_estimator_ = meta.fit(matrix[valid], target[valid])
        else:
            self.meta_estimator_ = None
        self.estimators_ = _fit_ensemble_members(self.estimators, X, y, "OOFStackingRegressor")
        self.n_features_in_ = _n_features(X, len(self.estimators_))
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        base_preds = _predict_ensemble_matrix(self.estimators_, X)
        if self.meta_estimator_ is None:
            return np.mean(base_preds, axis=1)
        return np.asarray(self.meta_estimator_.predict(base_preds), dtype="float64")


def _l1_simplex_weights(oof_matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    matrix = np.asarray(oof_matrix, dtype="float64")
    y = np.asarray(target, dtype="float64")
    n_models = matrix.shape[1]
    valid = np.isfinite(matrix).all(axis=1) & np.isfinite(y)
    if int(valid.sum()) < 2 or n_models == 0:
        return np.full(n_models, 1.0 / max(n_models, 1))
    P = matrix[valid]
    t = y[valid]
    n = len(t)
    c = np.concatenate([np.zeros(n_models), np.ones(2 * n)])
    A_eq = sparse.vstack(
        [
            sparse.hstack(
                [sparse.csr_matrix(np.ones((1, n_models))), sparse.csr_matrix((1, 2 * n))],
                format="csc",
            ),
            sparse.hstack(
                [sparse.csc_matrix(P), -sparse.eye(n, format="csc"), sparse.eye(n, format="csc")],
                format="csc",
            ),
        ],
        format="csc",
    )
    b_eq = np.concatenate([[1.0], np.asarray(t, dtype="float64").ravel()])
    bounds = [(0.0, 1.0)] * n_models + [(0.0, None)] * (2 * n)
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.success and res.x is not None:
        w = np.clip(np.asarray(res.x[:n_models], dtype="float64"), 0.0, None)
        if w.sum() > 0:
            return w / w.sum()
    return np.full(n_models, 1.0 / n_models)


def _shrunk_l1_simplex_weights(
    oof_matrix: np.ndarray,
    target: np.ndarray,
    shrinkage: float = 0.25,
) -> np.ndarray:
    matrix = np.asarray(oof_matrix, dtype="float64")
    y = np.asarray(target, dtype="float64")
    n_models = matrix.shape[1]
    if n_models == 0:
        return np.empty(0, dtype="float64")
    uniform = np.full(n_models, 1.0 / n_models, dtype="float64")
    valid = np.isfinite(matrix).all(axis=1) & np.isfinite(y)
    if int(valid.sum()) < 2:
        return uniform
    P = matrix[valid]
    t = y[valid]
    n = float(len(t))
    eps = 1e-6
    lam = max(float(shrinkage), 0.0)

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        resid = P @ w - t
        denom = np.sqrt(resid * resid + eps)
        loss = float(np.mean(denom) + lam * np.sum((w - uniform) ** 2))
        grad = (P.T @ (resid / denom)) / n + 2.0 * lam * (w - uniform)
        return loss, grad

    res = minimize(
        obj_and_grad,
        uniform,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": np.ones_like}],
        options={"maxiter": 200, "ftol": 1e-8},
    )
    if res.success and res.x is not None:
        w = np.clip(np.asarray(res.x, dtype="float64"), 0.0, None)
        if w.sum() > 0:
            return w / w.sum()
    return uniform


class L1SimplexBlender(RegressorMixin, BaseEstimator):
    """Exact L1-minimizing simplex blender on inner OOF predictions."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        *,
        cv_mode: str = "kfold",
        n_splits: int = 4,
        grouping_mode: str = "v2",
        min_train_checkout_days: int = 0,
        seed: int = 42,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.cv_mode = cv_mode
        self.n_splits = n_splits
        self.grouping_mode = grouping_mode
        self.min_train_checkout_days = min_train_checkout_days
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def fit(self, X: Any, y: Any) -> L1SimplexBlender:
        if not self.estimators:
            raise ValueError("L1SimplexBlender requires at least one estimator.")
        target = np.asarray(y, dtype="float64").reshape(-1)
        matrix, valid = _resolve_oof(
            self.estimators,
            X,
            y,
            cv_mode=self.cv_mode,
            n_splits=self.n_splits,
            grouping_mode=self.grouping_mode,
            min_train_checkout_days=self.min_train_checkout_days,
            seed=self.seed,
            groups=self.groups,
            oof_matrix=self.oof_matrix,
            oof_valid_mask=self.oof_valid_mask,
            oof_target_crc=self.oof_target_crc,
        )
        self.oof_valid_rows_ = int(valid.sum())
        self.weights_ = _l1_simplex_weights(matrix[valid], target[valid])
        self.estimators_ = _fit_ensemble_members(self.estimators, X, y, "L1SimplexBlender")
        self.n_features_in_ = _n_features(X, len(self.estimators_))
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimators_", "weights_"])
        return _predict_ensemble_matrix(self.estimators_, X) @ self.weights_


class ShrunkL1SimplexBlender(RegressorMixin, BaseEstimator):
    """Shrunk L1-simplex blender with low-OOF uniform ``1/K`` fallback."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        *,
        shrinkage: float = 0.25,
        min_oof_rows: int = 60,
        cv_mode: str = "kfold",
        n_splits: int = 4,
        grouping_mode: str = "v2",
        min_train_checkout_days: int = 0,
        seed: int = 42,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.shrinkage = shrinkage
        self.min_oof_rows = min_oof_rows
        self.cv_mode = cv_mode
        self.n_splits = n_splits
        self.grouping_mode = grouping_mode
        self.min_train_checkout_days = min_train_checkout_days
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def fit(self, X: Any, y: Any) -> ShrunkL1SimplexBlender:
        if not self.estimators:
            raise ValueError("ShrunkL1SimplexBlender requires at least one estimator.")
        target = np.asarray(y, dtype="float64").reshape(-1)
        n_models = len(self.estimators)
        uniform = np.full(n_models, 1.0 / n_models, dtype="float64")
        has_matching_oof = (
            self.oof_matrix is not None
            and np.asarray(self.oof_matrix).shape == (len(target), n_models)
            and (self.oof_target_crc is None or _target_crc32(target) == int(self.oof_target_crc))
        )

        if not has_matching_oof and len(target) < int(self.min_oof_rows):
            self.oof_valid_rows_ = 0
            self.weights_ = uniform
            self.used_uniform_fallback_ = True
        else:
            matrix, valid = _resolve_oof(
                self.estimators,
                X,
                y,
                cv_mode=self.cv_mode,
                n_splits=self.n_splits,
                grouping_mode=self.grouping_mode,
                min_train_checkout_days=self.min_train_checkout_days,
                seed=self.seed,
                groups=self.groups,
                oof_matrix=self.oof_matrix,
                oof_valid_mask=self.oof_valid_mask,
                oof_target_crc=self.oof_target_crc,
            )
            self.oof_valid_rows_ = int(valid.sum())
            if self.oof_valid_rows_ < int(self.min_oof_rows):
                self.weights_ = uniform
                self.used_uniform_fallback_ = True
            else:
                self.weights_ = _shrunk_l1_simplex_weights(
                    matrix[valid], target[valid], shrinkage=float(self.shrinkage)
                )
                self.used_uniform_fallback_ = False

        self.estimators_ = _fit_ensemble_members(self.estimators, X, y, "ShrunkL1SimplexBlender")
        self.n_features_in_ = _n_features(X, n_models)
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimators_", "weights_"])
        return _predict_ensemble_matrix(self.estimators_, X) @ self.weights_


# ---------------------------------------------------------------------------
# Promotion guard, diversity pool selection, and holdout slice diagnostics
# ---------------------------------------------------------------------------


def choose_promotion(
    tuned_score: float,
    default_score: float,
    baseline_score: float | None = None,
    *,
    lower_is_better: bool = True,
) -> dict[str, Any]:
    """Never promote tuned hyperparameters worse than default or baseline on CV."""
    t_val = float(tuned_score)
    d_val = float(default_score)
    if lower_is_better:
        threshold = min(d_val, float(baseline_score)) if baseline_score is not None else d_val
        promote = t_val <= threshold
    else:
        threshold = max(d_val, float(baseline_score)) if baseline_score is not None else d_val
        promote = t_val >= threshold
    return {
        "promote": bool(promote),
        "source": "tuned" if promote else "default_params",
        "tuned_score": t_val,
        "threshold": threshold,
    }


def ensemble_family_bucket(model_name: str) -> str:
    """Assign *model_name* to a diversity family bucket."""
    low = model_name.lower()
    if "logtrend" in low or "log_trend" in low:
        return "detrended_log"
    if "detrended" in low:
        return "detrended"
    if any(k in low for k in ("mlp", "neural")):
        return "neural"
    if any(k in low for k in ("lasso", "elastic", "ridge", "huber", "svr", "trend_residual")):
        return "linear"
    if "catboost" in low or low == "cb":
        return "tree_catboost"
    if "lgbm" in low or "lightgbm" in low:
        return "tree_lgbm"
    if "xgb" in low:
        return "tree_xgb"
    if "hgbr" in low or "histgradient" in low:
        return "tree_hgbr"
    if "forest" in low or "rf" in low:
        return "tree_rf"
    return "other"


def _extract_metric(entry: dict[str, Any], metric_key: str) -> float:
    if metric_key in entry:
        return float(entry[metric_key])
    metrics = entry.get("metrics") or entry.get("cv_metrics") or {}
    if metric_key in metrics:
        return float(metrics[metric_key])
    raise KeyError(f"Metric {metric_key!r} not found in entry {entry.get('model_key', entry)}.")


def select_diverse_ensemble_pool(
    scored_models: list[dict[str, Any]],
    *,
    k: int = 3,
    margin: float = 1.0,
    metric_key: str = "val_rmse_mean",
) -> list[dict[str, Any]]:
    """Select top-*k* strong models while encouraging distinct model-family diversity."""
    if not scored_models:
        return []
    ordered = sorted(scored_models, key=lambda item: _extract_metric(item, metric_key))
    best_score = _extract_metric(ordered[0], metric_key)
    eligible = [m for m in ordered if _extract_metric(m, metric_key) <= best_score + float(margin)]

    def _name_of(item: dict[str, Any]) -> str:
        return str(item.get("model_key") or item.get("model") or item.get("name") or "")

    picked: list[dict[str, Any]] = [ordered[0]]
    picked_names = {_name_of(ordered[0])}
    seen_buckets = {ensemble_family_bucket(_name_of(ordered[0]))}

    for item in eligible:
        if len(picked) >= k:
            break
        name = _name_of(item)
        if name in picked_names:
            continue
        bucket = ensemble_family_bucket(name)
        if bucket not in seen_buckets:
            picked.append(item)
            picked_names.add(name)
            seen_buckets.add(bucket)

    for item in eligible:
        if len(picked) >= k:
            break
        name = _name_of(item)
        if name not in picked_names:
            picked.append(item)
            picked_names.add(name)

    if len(picked) < min(2, k) and len(ordered) >= 2:
        for item in ordered:
            name = _name_of(item)
            if name not in picked_names:
                picked.append(item)
                break
    return picked


def write_holdout_diagnostics(
    model_name: str,
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: Any,
    report_dir: str | Path,
) -> dict[str, Path]:
    """Write holdout residual slices by ADR band, room, segment, arrival/booking month, LeadTime."""
    predictions = np.asarray(pipeline.predict(X_test), dtype="float64").reshape(-1)
    yt = np.asarray(y_test, dtype="float64").reshape(-1)
    errors = yt - predictions
    frame = pd.DataFrame(
        {
            "y_true": yt,
            "y_pred": predictions,
            "abs_error": np.abs(errors),
            "sq_error": errors * errors,
            "signed_error": errors,
        }
    )
    for column in ("ReservedRoomType", "MarketSegment"):
        if column in X_test.columns:
            frame[column] = X_test[column].astype(str).to_numpy()

    arr_dates = arrival_dates_from_features(X_test)
    if arr_dates is not None and arr_dates.notna().all():
        frame["arrival_month"] = arr_dates.dt.month_name().astype(str).to_numpy()
    elif "ArrivalDateMonth" in X_test.columns:
        frame["arrival_month"] = X_test["ArrivalDateMonth"].astype(str).to_numpy()

    book_dates = booking_dates_from_features(X_test)
    if book_dates is not None and book_dates.notna().all():
        frame["booking_month"] = book_dates.dt.strftime("%Y-%m").to_numpy()

    if "LeadTime" in X_test.columns:
        lt = pd.to_numeric(X_test["LeadTime"], errors="coerce").fillna(-1.0)
        frame["lead_time_bucket"] = pd.cut(
            lt,
            bins=[-np.inf, 0.5, 7.5, 30.5, 90.5, 180.5, np.inf],
            labels=["0", "1-7", "8-30", "31-90", "91-180", ">180"],
        ).astype(str)

    frame["adr_band"] = pd.cut(
        frame["y_true"],
        bins=[-np.inf, 0.0, 75.0, 125.0, 200.0, 500.0, np.inf],
        labels=["<=0", "0-75", "75-125", "125-200", "200-500", ">500"],
    ).astype(str)

    slices: list[pd.DataFrame] = []
    for key in (
        "adr_band",
        "ReservedRoomType",
        "MarketSegment",
        "arrival_month",
        "booking_month",
        "lead_time_bucket",
    ):
        if key not in frame.columns:
            continue
        grouped = (
            frame.groupby(key, dropna=False)
            .agg(
                n=("abs_error", "size"),
                mae=("abs_error", "mean"),
                mse=("sq_error", "mean"),
                bias=("signed_error", "mean"),
            )
            .reset_index()
            .rename(columns={key: "slice"})
        )
        grouped["rmse"] = np.sqrt(grouped.pop("mse"))
        grouped.insert(1, "dimension", key)
        slices.append(grouped)

    table = (
        pd.concat(slices, ignore_index=True)[["slice", "dimension", "n", "rmse", "mae", "bias"]]
        if slices
        else pd.DataFrame(columns=["slice", "dimension", "n", "rmse", "mae", "bias"])
    )

    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name).strip("_") or "model"
    csv_path = out_dir / f"{safe_name}_holdout_diagnostics.csv"
    md_path = out_dir / f"{safe_name}_holdout_diagnostics.md"
    table.to_csv(csv_path, index=False)

    rmse_all = float(root_mean_squared_error(yt, predictions))
    mae_all = float(mean_absolute_error(yt, predictions))
    r2_all = float(r2_score(yt, predictions)) if len(yt) >= 2 else float("nan")
    medae_all = float(np.median(np.abs(errors)))
    lines = [
        f"# Holdout Diagnostics — `{model_name}`",
        "",
        f"Holdout RMSE={rmse_all:.3f} | MAE={mae_all:.3f} | R2={r2_all:.4f} "
        f"| MedAE={medae_all:.3f} | n={len(frame)}",
        "",
        "| dimension | slice | n | RMSE | MAE | bias (true - pred) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['dimension']} | {row['slice']} | {int(row['n'])} | "
            f"{row['rmse']:.3f} | {row['mae']:.3f} | {row['bias']:.3f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"csv": csv_path, "markdown": md_path}


__all__ = [
    "L1SimplexBlender",
    "MedianVotingRegressor",
    "OOFStackingRegressor",
    "ShrunkL1SimplexBlender",
    "TrimmedMeanVotingRegressor",
    "WeightedAverageRegressor",
    "choose_promotion",
    "ensemble_family_bucket",
    "select_diverse_ensemble_pool",
    "write_holdout_diagnostics",
]
