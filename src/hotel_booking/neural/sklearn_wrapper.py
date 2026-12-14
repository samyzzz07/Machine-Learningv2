"""Scikit-learn compatible regressor wrapper around the pure-NumPy :class:`MLP`."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from hotel_booking.neural.mlp import MLP, MLPConfig


def _to_dense_array(X: Any, dtype: Any = np.float64) -> np.ndarray:
    if sparse.issparse(X):
        return np.asarray(X.toarray(), dtype=dtype)
    return np.asarray(X, dtype=dtype)


class NumpyMLPRegressor(RegressorMixin, BaseEstimator):
    """Sklearn-compatible wrapper around :class:`hotel_booking.neural.mlp.MLP`.

    Performs fold-local validation splitting (for early stopping) and fold-local
    target standardization strictly inside :meth:`fit`.
    """

    def __init__(
        self,
        hidden: tuple[int, ...] = (128, 64),
        activation: str = "silu",
        norm: str = "layer",
        dropout: float = 0.1,
        weight_decay: float = 1e-4,
        optimizer: str = "adamw",
        lr: float = 1e-3,
        momentum: float = 0.9,
        scheduler: str = "cosine",
        batch_size: int = 256,
        epochs: int = 120,
        patience: int = 15,
        grad_clip: float | None = 1.0,
        init: str = "he",
        loss: str = "huber",
        huber_delta: float = 10.0,
        val_fraction: float = 0.15,
        standardize_target: bool = True,
        seed: int = 42,
        dtype: str = "float32",
    ) -> None:
        self.hidden = hidden
        self.activation = activation
        self.norm = norm
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.optimizer = optimizer
        self.lr = lr
        self.momentum = momentum
        self.scheduler = scheduler
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.init = init
        self.loss = loss
        self.huber_delta = huber_delta
        self.val_fraction = val_fraction
        self.standardize_target = standardize_target
        self.seed = seed
        self.dtype = dtype

    def fit(self, X: Any, y: Any, sample_weight: np.ndarray | None = None) -> NumpyMLPRegressor:
        del sample_weight
        X_arr = _to_dense_array(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(X_arr) != len(y_arr):
            raise ValueError("X and y must have identical row counts.")

        self.n_features_in_ = int(X_arr.shape[1]) if X_arr.ndim > 1 else 1
        n_rows = len(X_arr)
        use_val = float(self.val_fraction) > 0.0 and n_rows >= 20
        if use_val:
            rng = np.random.default_rng(int(self.seed))
            perm = rng.permutation(n_rows)
            n_val = max(2, int(round(n_rows * float(self.val_fraction))))
            n_val = min(n_val, n_rows - 5)
            val_idx = perm[:n_val]
            tr_idx = perm[n_val:]
            X_tr, y_tr = X_arr[tr_idx], y_arr[tr_idx]
            X_va, y_va = X_arr[val_idx], y_arr[val_idx]
        else:
            X_tr, y_tr = X_arr, y_arr
            X_va, y_va = None, None

        if self.standardize_target:
            self.y_mean_ = float(np.mean(y_tr))
            std = float(np.std(y_tr))
            self.y_std_ = std if std > 1e-8 else 1.0
            y_tr_scaled = (y_tr - self.y_mean_) / self.y_std_
            y_va_scaled = (
                (y_va - self.y_mean_) / self.y_std_ if y_va is not None else None
            )
            eff_delta = float(self.huber_delta) / self.y_std_
        else:
            self.y_mean_ = 0.0
            self.y_std_ = 1.0
            y_tr_scaled = y_tr
            y_va_scaled = y_va
            eff_delta = float(self.huber_delta)

        config = MLPConfig(
            task="regression",
            hidden=tuple(int(w) for w in self.hidden),
            activation=self.activation,
            norm=self.norm,
            dropout=float(self.dropout),
            weight_decay=float(self.weight_decay),
            optimizer=self.optimizer,
            lr=float(self.lr),
            momentum=float(self.momentum),
            scheduler=self.scheduler,
            batch_size=int(self.batch_size),
            epochs=int(self.epochs),
            patience=int(self.patience),
            grad_clip=self.grad_clip,
            init=self.init,
            loss=self.loss,
            huber_delta=max(eff_delta, 1e-4),
            seed=int(self.seed),
            dtype=self.dtype,
        )
        self.model_ = MLP(config)
        self.history_ = self.model_.fit(X_tr, y_tr_scaled, X_val=X_va, y_val=y_va_scaled)
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["model_", "y_mean_", "y_std_"])
        X_arr = _to_dense_array(X, dtype=np.float64)
        preds_scaled = self.model_.predict(X_arr)
        return preds_scaled * float(self.y_std_) + float(self.y_mean_)
