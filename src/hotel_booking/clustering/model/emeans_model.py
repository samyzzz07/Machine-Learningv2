"""CPU implementation of unbalanced E-means (Bessa et al., arXiv:2611.09501)."""

import math
from numbers import Integral, Real
from typing import Self

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_array, check_is_fitted

FeatureMatrix = np.ndarray | sparse.csr_matrix | sparse.csr_array


def _checked_matrix(X: object) -> FeatureMatrix:
    X = check_array(X, accept_sparse="csr", dtype=None)
    if X.dtype.kind not in "buif":
        raise ValueError("X must contain real numeric features.")
    return check_array(X, accept_sparse="csr", dtype=np.float64)


def _dense(X: FeatureMatrix) -> np.ndarray:
    return X.toarray() if sparse.issparse(X) else X


def _assign(X: FeatureMatrix, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(centers).all():
        raise ValueError("Centroid updates exceed float64 range.")
    n_samples, n_features = X.shape
    labels = np.empty(n_samples, dtype=np.intp)
    losses = np.empty(n_samples)
    # Bound the distance workspace and, for CSR, the temporary dense rows.
    chunk_size = max(1, 1_048_576 // (n_features + len(centers)))
    for start in range(0, n_samples, chunk_size):
        rows = slice(start, start + chunk_size)
        distances = cdist(_dense(X[rows]), centers, metric="sqeuclidean")
        nearest = distances.argmin(axis=1)
        labels[rows] = nearest
        losses[rows] = distances[np.arange(len(nearest)), nearest]
    if not np.isfinite(losses).all():
        raise ValueError("Squared assignment distances exceed float64 range.")
    return labels, losses


def _cluster_stats(X: FeatureMatrix, labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    membership = sparse.csr_matrix(
        (np.ones(len(labels)), (labels, np.arange(len(labels)))),
        shape=(k, len(labels)),
    )
    return _dense(membership @ X), np.bincount(labels, minlength=k)


def _revive(
    centers: np.ndarray, sums: np.ndarray, counts: np.ndarray, rng: np.random.Generator
) -> int:
    dead = counts < 0.1 * counts.mean()
    recipients = np.flatnonzero(dead)
    donors = np.flatnonzero(~dead & (counts > 0))
    n_splits = min(len(recipients), len(donors))
    if n_splits:
        weights = counts[donors] / counts[donors].sum()
        donors = rng.choice(donors, size=n_splits, replace=False, p=weights)
        recipients = recipients[:n_splits]
        delta = np.full(centers.shape[1], 1e-4)
        delta[1::2] *= -1
        centers[recipients] = centers[donors] * (1 + delta)
        centers[donors] *= 1 - delta
        counts[donors] *= 0.5
        counts[recipients] = counts[donors]
        for indices in (donors, recipients):
            sums[indices] = centers[indices] * counts[indices, None]
    return n_splits


class EMeans(ClusterMixin, BaseEstimator):
    """Cluster preprocessed dense or CSR features with squared Euclidean distance.

    The default batch and initial EMA decay use the Faiss E-means scaling laws.
    A manual decay is the initial retention factor, gamma, in [0, 1).
    Each epoch is a shuffled pass over the training set. Loss history records
    fixed-sample training MSE after each pass, with finalization loss stored
    separately on the same training sample.
    """

    def __init__(
        self,
        n_clusters: int = 5,
        *,
        batch_size: int | None = None,
        decay: float | None = None,
        max_epochs: int = 5,
        random_state: int | None = 42,
    ):
        self.n_clusters = n_clusters
        self.batch_size = batch_size
        self.decay = decay
        self.max_epochs = max_epochs
        self.random_state = random_state

    def _training_recipe(self, n: int, d: int) -> tuple[int, float]:
        for name in ("n_clusters", "max_epochs", "batch_size"):
            value = getattr(self, name)
            if name == "batch_size" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.n_clusters > n:
            raise ValueError("n_clusters cannot exceed the number of training rows.")
        if self.decay is not None and (
            isinstance(self.decay, bool)
            or not isinstance(self.decay, Real)
            or not 0 <= self.decay < 1
        ):
            raise ValueError("decay must be in [0, 1).")

        k, epochs = self.n_clusters, self.max_epochs
        batch = self.batch_size
        if batch is None:
            # Faiss chooses the quality law for low-dimensional data.
            coefficient = 0.00439175 if d <= 16 else 0.035134
            fitted_batch = coefficient * k**0.134749 * n**0.876473 * epochs**0.813344
            rounded = 2 ** max(0, math.floor(math.log2(fitted_batch) + 0.5))
            cap = n // 2 if d <= 16 else 2 ** max(0, math.floor(math.log2(n / 2) + 0.5))
            batch = max(1, min(rounded, cap))
        batch = min(int(batch), n)
        if self.decay is None:
            alpha = 0.8244 * k**-0.4617 * batch**0.9003 * n**-0.4498 * epochs**-0.1057
            return batch, float(np.clip(alpha, 1e-4, 1.0))
        return batch, 1.0 - float(self.decay)

    def fit(self, X: object, y: object = None) -> Self:
        """Fit E-means and recompute training assignments using the final centers."""
        X = _checked_matrix(X)
        n, d = X.shape
        batch_size, alpha0 = self._training_recipe(n, d)
        k = int(self.n_clusters)
        rng = np.random.default_rng(self.random_state)
        centers = _dense(X[rng.choice(n, size=k, replace=False)]).copy()
        counts = np.full(k, 2.0**-16)
        sums = counts[:, None] * centers
        closing_sums = np.zeros_like(centers)
        closing_counts = np.zeros(k, dtype=np.intp)
        checkpoint_rng = np.random.default_rng(0)
        checkpoint = X[checkpoint_rng.choice(n, size=2048, replace=False)] if n > 2048 else X
        history = []
        total_steps = math.ceil(n / batch_size) * self.max_epochs
        step = n_revived = 0

        for epoch in range(self.max_epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                batch = X[order[start : start + batch_size]]
                labels, _ = _assign(batch, centers)
                batch_sums, batch_counts = _cluster_stats(batch, labels, k)
                alpha = alpha0 * (0.1 + 0.45 * (1 + math.cos(math.pi * step / total_steps)))
                counts = (1 - alpha) * counts + alpha * batch_counts
                sums = (1 - alpha) * sums + alpha * batch_sums
                # With alpha=1, an empty cluster has zero mass. Keep its center.
                np.divide(sums, counts[:, None], out=centers, where=counts[:, None] > 0)
                step += 1
                if d > 2 and step % 5 == 0:
                    n_revived += _revive(centers, sums, counts, rng)
                if epoch == self.max_epochs - 1:
                    closing_sums += batch_sums
                    closing_counts += batch_counts
            history.append(float(_assign(checkpoint, centers)[1].mean()))

        # The paper's last-epoch mean uses assignments made while centers move.
        np.divide(
            closing_sums,
            closing_counts[:, None],
            out=centers,
            where=closing_counts[:, None] > 0,
        )
        labels, losses = _assign(X, centers)
        inertia = float(losses.sum())
        if not np.isfinite(inertia):
            raise ValueError("Training inertia exceeds float64 range.")
        self.finalization_loss_ = float(_assign(checkpoint, centers)[1].mean())
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = inertia
        self.n_iter_ = self.max_epochs
        self.n_steps_ = step
        self.n_features_in_ = d
        self.loss_history_ = history
        self.batch_size_ = batch_size
        self.decay_ = 1 - alpha0
        self.n_revived_ = n_revived
        return self

    def predict_with_loss(self, X: object) -> tuple[np.ndarray, np.ndarray]:
        """Return cluster labels and one squared assignment distance per observation."""
        check_is_fitted(self, "cluster_centers_")
        X = _checked_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}.")
        return _assign(X, self.cluster_centers_)

    def predict(self, X: object) -> np.ndarray:
        """Return nearest finalized centroid labels without updating the model."""
        return self.predict_with_loss(X)[0]

    def fit_predict(self, X: object, y: object = None) -> np.ndarray:
        """Fit the model and return final training labels."""
        return self.fit(X, y).labels_
