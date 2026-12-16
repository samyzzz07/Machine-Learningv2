"""Nezar-inspired cluster representativeness evaluation engine.

Adapts the idea of selecting one representative per cluster (Nezar et al., SoMeT 2026)
to general unsupervised clustering pipelines:

1. Selects one deterministic training medoid per active cluster under the clustering
   dissimilarity (Euclidean, Manhattan, Cosine, Spearman rank correlation, precomputed,
   or custom callable).
2. Evaluates held-out samples using the clusterer's native ``predict()`` method when
   available, or a documented train-fitted out-of-sample assignment rule otherwise.
   When assignment uses nearest medoids, that dependence is explicitly flagged.
3. Evaluates held-out distances in independent measurement views excluded from
   clustering and tuning whenever available, and always reports
   ``within_feature_space`` representativeness separately.
4. Compares each k-representative configuration at matched representative count ``k``
   against repeated seeded random-one-per-cluster selection and partition-free global
   k-representative baselines (repeated global random and deterministic farthest-first)
   under both:
   - ``nearest_representative`` (common assignment rule in clustering space for fair
     head-to-head comparison of representative sets), and
   - ``assigned_cluster`` (distance to the representative of each sample's assigned
     cluster, for per-group failure diagnostics).
5. Explicitly reports singletons, clusters missing in held-out data, unassigned/noise
   fractions, and both sample-weighted and cluster-averaged (macro) summaries.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hotel_booking.clustering.config import COL_ADR, COL_CANCEL, SEED
from hotel_booking.clustering.preprocessing.data_loader import as_dense_float

MetricSpec = str | Callable[[np.ndarray, np.ndarray], np.ndarray]

_CDIST_ALIASES: dict[str, str] = {
    "euclidean": "euclidean",
    "sqeuclidean": "sqeuclidean",
    "manhattan": "cityblock",
    "cityblock": "cityblock",
    "cosine": "cosine",
}

_STANDARD_FEATURE_METRICS = frozenset(set(_CDIST_ALIASES) | {"spearman"})

# Maps derived clustering feature names back to raw source columns for leakage checks.
_DERIVED_FEATURE_SOURCES: dict[str, tuple[str, ...]] = {
    "ADR_clipped": (COL_ADR, "ADR"),
    "TotalNights": ("StaysInWeekendNights", "StaysInWeekNights"),
    "TotalGuests": ("Adults", "Children", "Babies"),
    "HasWeekend": ("StaysInWeekendNights",),
    "HasSpecialReq": ("TotalOfSpecialRequests",),
    "HasPreviousCancellation": ("PreviousCancellations",),
    "HasPreviousBookings": ("PreviousBookingsNotCanceled",),
    "WeekendRatio": ("StaysInWeekendNights", "StaysInWeekNights", "TotalNights"),
    "RequestsPerNight": (
        "TotalOfSpecialRequests",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "TotalNights",
    ),
}


@dataclass(frozen=True)
class MedoidRecord:
    """Single deterministic training medoid for one active cluster."""

    cluster_id: Any
    train_pos: int
    sample_id: Any
    train_size: int
    is_singleton: bool
    total_intra_distance: float
    mean_intra_distance: float


@dataclass(frozen=True)
class MedoidSelection:
    """Collection of training medoids plus training coverage/noise accounting."""

    medoids: dict[Any, MedoidRecord]
    n_train_total: int
    n_train_assigned: int
    n_train_noise: int
    train_assigned_fraction: float
    n_singletons: int
    metric: str

    @property
    def cluster_ids(self) -> list[Any]:
        return list(self.medoids.keys())

    @property
    def train_positions(self) -> np.ndarray:
        return np.array([self.medoids[cid].train_pos for cid in self.medoids], dtype=int)

    @property
    def n_representatives(self) -> int:
        return len(self.medoids)


@dataclass(frozen=True)
class EvaluationView:
    """One measurement space in which held-out representativeness is scored."""

    name: str
    is_independent: bool
    description: str
    metric: MetricSpec = "euclidean"
    X_train: np.ndarray | None = None
    X_eval: np.ndarray | None = None
    D_eval_train: np.ndarray | None = None
    feature_names: tuple[str, ...] = ()

    def metric_label(self) -> str:
        return self.metric if isinstance(self.metric, str) else getattr(
            self.metric, "__name__", "callable"
        )


@dataclass
class RepresentativenessResult:
    """Complete output tables and metadata from one representativeness evaluation."""

    summary_df: pd.DataFrame
    baseline_df: pd.DataFrame
    per_cluster_df: pd.DataFrame
    medoid_selection: MedoidSelection
    metadata: dict[str, Any] = field(default_factory=dict)


def _deterministic_id_key(sample_id: Any, position: int) -> tuple[int, Any, int]:
    """Build a total-order key for deterministic tie-breaking across mixed ID types."""
    if isinstance(sample_id, (int, np.integer)):
        return (0, int(sample_id), int(position))
    if isinstance(sample_id, (float, np.floating)) and np.isfinite(sample_id):
        return (0, float(sample_id), int(position))
    return (1, str(sample_id), int(position))


def _is_valid_label_mask(labels: np.ndarray, noise_label: Any = -1) -> np.ndarray:
    """Return boolean mask of non-noise, non-missing cluster labels."""
    arr = np.asarray(labels)
    valid = ~pd.isna(arr)
    if noise_label is not None:
        valid = valid & (arr != noise_label)
    return np.asarray(valid, dtype=bool)


def _spearman_rank_normalize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise average ranks centered and L2-normalized for correlation distance."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Input feature matrix must be 2D.")
    if arr.shape[1] < 2:
        # Correlation across < 2 features is undefined (constant rank vector).
        return np.zeros_like(arr, dtype=float), np.ones(len(arr), dtype=bool)
    ranks = rankdata(arr, axis=1, method="average")
    centered = ranks - ranks.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    is_const = norms <= 1e-12
    normalized = np.zeros_like(centered, dtype=float)
    non_const = ~is_const
    if np.any(non_const):
        normalized[non_const] = centered[non_const] / norms[non_const, None]
    return normalized, is_const


def pairwise_dissimilarity(
    A: np.ndarray,
    B: np.ndarray | None = None,
    *,
    metric: MetricSpec = "euclidean",
) -> np.ndarray:
    """Compute pairwise dissimilarity matrix between rows of A and B.

    Supports ``euclidean``, ``sqeuclidean``, ``manhattan``/``cityblock``, ``cosine``,
    ``spearman`` (row-wise 1 - Spearman rho with constant rows set to 1.0),
    ``precomputed`` (returns A as a float matrix), or a custom callable.
    """
    if isinstance(metric, str) and metric == "precomputed":
        D = np.asarray(A, dtype=float)
        if D.ndim != 2:
            raise ValueError("Precomputed dissimilarity must be a 2D matrix.")
        return D

    A_arr = as_dense_float(A)
    is_self = B is None
    B_arr = A_arr if is_self else as_dense_float(B)

    if len(A_arr) == 0 or len(B_arr) == 0:
        return np.empty((len(A_arr), len(B_arr)), dtype=float)

    if callable(metric):
        D = np.asarray(metric(A_arr, B_arr), dtype=float)
        if D.shape != (len(A_arr), len(B_arr)):
            raise ValueError(
                f"Custom metric returned shape {D.shape}, expected {(len(A_arr), len(B_arr))}."
            )
        if is_self:
            np.fill_diagonal(D, 0.0)
        return D

    metric_lower = str(metric).lower()
    if metric_lower == "spearman":
        Ra, const_a = _spearman_rank_normalize(A_arr)
        if is_self:
            Rb, const_b = Ra, const_a
        else:
            Rb, const_b = _spearman_rank_normalize(B_arr)
        corr = np.clip(Ra @ Rb.T, -1.0, 1.0)
        D = 1.0 - corr
        if np.any(const_a):
            D[const_a, :] = 1.0
        if np.any(const_b):
            D[:, const_b] = 1.0
        D = np.clip(D, 0.0, 2.0)
        if is_self:
            np.fill_diagonal(D, 0.0)
        return D

    if metric_lower in _CDIST_ALIASES:
        scipy_metric = _CDIST_ALIASES[metric_lower]
        D = cdist(A_arr, B_arr, metric=scipy_metric)
        if scipy_metric == "cosine":
            # Undefined cosine distance for zero vectors defaults to 1.0 (orthogonal).
            D = np.clip(np.nan_to_num(D, nan=1.0, posinf=2.0, neginf=0.0), 0.0, 2.0)
        if is_self:
            np.fill_diagonal(D, 0.0)
        return D

    raise ValueError(
        f"Unsupported dissimilarity metric {metric!r}. Supported: "
        f"{sorted(_STANDARD_FEATURE_METRICS | {'precomputed'})} or a callable."
    )


def _exact_total_dissimilarities(
    X_sub: np.ndarray,
    *,
    metric: MetricSpec,
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute exact sum_j d(i, j) for each row i in X_sub with bounded memory."""
    m = len(X_sub)
    if m <= 1:
        return np.zeros(m, dtype=float)

    if isinstance(metric, str) and metric.lower() == "spearman":
        # Exact O(m * d) total row-wise Spearman dissimilarity.
        R, is_const = _spearman_rank_normalize(X_sub)
        non_const = ~is_const
        totals = np.full(m, float(m - 1), dtype=float)
        if np.any(non_const):
            sum_r = R[non_const].sum(axis=0)
            # For non-constant i: sum_{j != i} d(i, j) = m - (R_i . sum_{j in non_const} R_j)
            # since self term is (1 - R_i.R_i) = 0 and constant rows contribute 1.0 each.
            totals[non_const] = np.maximum(0.0, float(m) - (R[non_const] @ sum_r))
        return totals

    if isinstance(metric, str) and metric.lower() in _CDIST_ALIASES:
        # Exact multiplicity compression: identical feature vectors share exact row sums.
        unique_rows, inv, counts = np.unique(
            X_sub, axis=0, return_inverse=True, return_counts=True
        )
        n_unique = len(unique_rows)
        if n_unique == 1:
            return np.zeros(m, dtype=float)
        weights = counts.astype(float)
        unique_totals = np.empty(n_unique, dtype=float)
        for start in range(0, n_unique, chunk_size):
            end = min(start + chunk_size, n_unique)
            D_block = pairwise_dissimilarity(
                unique_rows[start:end], unique_rows, metric=metric
            )
            # Diagonal entries (same unique vector) have zero distance.
            block_idx = np.arange(end - start)
            D_block[block_idx, start + block_idx] = 0.0
            unique_totals[start:end] = D_block @ weights
        return unique_totals[inv]

    # Generic callable fallback (chunked).
    totals = np.empty(m, dtype=float)
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        D_block = pairwise_dissimilarity(X_sub[start:end], X_sub, metric=metric)
        block_idx = np.arange(end - start)
        D_block[block_idx, start + block_idx] = 0.0
        totals[start:end] = D_block.sum(axis=1)
    return totals


def select_cluster_medoids(
    X_train: np.ndarray,
    train_labels: np.ndarray,
    *,
    metric: MetricSpec = "euclidean",
    sample_ids: Sequence[Any] | None = None,
    noise_label: Any = -1,
    tie_tol: float = 1e-12,
) -> MedoidSelection:
    """Select one deterministic training medoid per active cluster.

    Parameters
    ----------
    X_train:
        2D training feature matrix, or square (n_train, n_train) precomputed
        dissimilarity matrix when ``metric="precomputed"``.
    train_labels:
        1D cluster label array for training samples.
    metric:
        Dissimilarity metric matching the clustering pipeline.
    sample_ids:
        Optional training sample identifiers aligned with ``X_train``.
        Defaults to ``0..n_train-1``.
    noise_label:
        Label denoting noise/unassigned training samples (excluded from medoid
        selection and reported explicitly in ``MedoidSelection``).
    tie_tol:
        Relative tolerance for deterministic tie-breaking on total dissimilarity.
    """
    labels = np.asarray(train_labels)
    n_train = len(labels)
    if sample_ids is None:
        ids_list: list[Any] = list(range(n_train))
    else:
        ids_list = list(sample_ids)
        if len(ids_list) != n_train:
            raise ValueError("sample_ids length must match train_labels length.")

    is_precomputed = isinstance(metric, str) and metric == "precomputed"
    X_arr = np.asarray(X_train, dtype=float) if is_precomputed else as_dense_float(X_train)
    if is_precomputed:
        if X_arr.shape != (n_train, n_train):
            raise ValueError(
                f"Precomputed X_train must have shape {(n_train, n_train)}, got {X_arr.shape}."
            )
    elif len(X_arr) != n_train:
        raise ValueError("X_train and train_labels must have the same number of rows.")

    valid_mask = _is_valid_label_mask(labels, noise_label=noise_label)
    n_assigned = int(valid_mask.sum())
    n_noise = int(n_train - n_assigned)
    assigned_frac = float(n_assigned / n_train) if n_train > 0 else float("nan")

    active_clusters = sorted(
        np.unique(labels[valid_mask]).tolist(),
        key=lambda c: _deterministic_id_key(c, 0),
    )

    medoids: dict[Any, MedoidRecord] = {}
    n_singletons = 0
    for cid in active_clusters:
        idx = np.flatnonzero(valid_mask & (labels == cid))
        cluster_size = len(idx)
        if cluster_size == 1:
            pos = int(idx[0])
            n_singletons += 1
            medoids[cid] = MedoidRecord(
                cluster_id=cid,
                train_pos=pos,
                sample_id=ids_list[pos],
                train_size=1,
                is_singleton=True,
                total_intra_distance=0.0,
                mean_intra_distance=0.0,
            )
            continue

        if is_precomputed:
            sub_D = X_arr[np.ix_(idx, idx)]
            totals = sub_D.sum(axis=1) - np.diag(sub_D)
        else:
            totals = _exact_total_dissimilarities(X_arr[idx], metric=metric)

        min_total = float(np.min(totals))
        tol = tie_tol * max(1.0, abs(min_total))
        tied_local = np.flatnonzero(totals <= min_total + tol)
        best_local = min(
            tied_local,
            key=lambda j: _deterministic_id_key(ids_list[int(idx[j])], int(idx[j])),
        )
        best_pos = int(idx[int(best_local)])
        best_total = float(totals[int(best_local)])
        medoids[cid] = MedoidRecord(
            cluster_id=cid,
            train_pos=best_pos,
            sample_id=ids_list[best_pos],
            train_size=int(cluster_size),
            is_singleton=False,
            total_intra_distance=best_total,
            mean_intra_distance=float(best_total / (cluster_size - 1)),
        )

    metric_label = metric if isinstance(metric, str) else getattr(metric, "__name__", "callable")
    return MedoidSelection(
        medoids=medoids,
        n_train_total=n_train,
        n_train_assigned=n_assigned,
        n_train_noise=n_noise,
        train_assigned_fraction=assigned_frac,
        n_singletons=n_singletons,
        metric=metric_label,
    )


def assign_by_nearest_centroid(
    X_train: np.ndarray,
    train_labels: np.ndarray,
    X_eval: np.ndarray,
    *,
    metric: MetricSpec = "euclidean",
    noise_label: Any = -1,
    max_radius_quantile: float | None = None,
) -> tuple[np.ndarray, str]:
    """Assign held-out samples to the nearest non-noise training cluster centroid.

    Optionally gates assignments by each cluster's training distance quantile
    (e.g., ``max_radius_quantile=0.99`` or ``1.0``) so out-of-distribution held-out
    points are marked as ``noise_label`` (useful for density-based models like HDBSCAN).
    """
    X_tr = as_dense_float(X_train)
    X_ev = as_dense_float(X_eval)
    labels = np.asarray(train_labels)
    valid_mask = _is_valid_label_mask(labels, noise_label=noise_label)
    active_ids = sorted(
        np.unique(labels[valid_mask]).tolist(),
        key=lambda c: _deterministic_id_key(c, 0),
    )
    if not active_ids:
        return (
            np.full(len(X_ev), noise_label, dtype=object if isinstance(noise_label, str) else int),
            "nearest_training_centroid (no active training clusters)",
        )

    centers = np.vstack([X_tr[valid_mask & (labels == c)].mean(axis=0) for c in active_ids])
    dists = pairwise_dissimilarity(X_ev, centers, metric=metric)
    nearest_col = np.argmin(dists, axis=1)
    nearest_dist = dists[np.arange(len(X_ev)), nearest_col]
    assigned = np.array([active_ids[j] for j in nearest_col])

    metric_name = metric if isinstance(metric, str) else getattr(metric, "__name__", "callable")
    if max_radius_quantile is None:
        return assigned, f"nearest_training_centroid ({metric_name})"

    if not 0.0 < float(max_radius_quantile) <= 1.0:
        raise ValueError("max_radius_quantile must lie in (0, 1].")

    radii = np.empty(len(active_ids), dtype=float)
    for col, cid in enumerate(active_ids):
        members = X_tr[valid_mask & (labels == cid)]
        member_dists = pairwise_dissimilarity(
            members, centers[col : col + 1], metric=metric
        ).ravel()
        radii[col] = float(np.quantile(member_dists, float(max_radius_quantile)))

    positive_radii = radii[radii > 0]
    fallback_radius = float(np.median(positive_radii)) if len(positive_radii) > 0 else 0.0
    effective_radii = np.where(radii > 0, radii, fallback_radius)
    outside = nearest_dist > effective_radii[nearest_col]
    if np.any(outside):
        assigned = assigned.copy()
        assigned[outside] = noise_label

    rule = (
        f"radius_gated_nearest_training_centroid ({metric_name}, "
        f"train_q={float(max_radius_quantile):.2f})"
    )
    return assigned, rule


def assign_by_nearest_medoid(
    X_train: np.ndarray | None,
    medoid_selection: MedoidSelection,
    X_eval: np.ndarray | None = None,
    *,
    metric: MetricSpec = "euclidean",
    D_eval_train: np.ndarray | None = None,
    noise_label: Any = -1,
) -> tuple[np.ndarray, str]:
    """Assign held-out samples to their nearest training medoid under ``metric``.

    Note: callers using this rule MUST set ``uses_nearest_medoid_assignment=True`` in
    ``evaluate_representativeness`` because within-feature-space distances then favor
    those medoids by construction.
    """
    cluster_ids = medoid_selection.cluster_ids
    medoid_pos = medoid_selection.train_positions
    n_eval = len(D_eval_train) if D_eval_train is not None else len(as_dense_float(X_eval))
    if not cluster_ids:
        return (
            np.full(n_eval, noise_label, dtype=int),
            "nearest_training_medoid (no active training clusters)",
        )

    if isinstance(metric, str) and metric == "precomputed":
        if D_eval_train is None:
            raise ValueError("D_eval_train is required when metric='precomputed'.")
        dists = np.asarray(D_eval_train, dtype=float)[:, medoid_pos]
    else:
        if X_train is None or X_eval is None:
            raise ValueError("X_train and X_eval are required for feature-based metrics.")
        X_tr = as_dense_float(X_train)
        X_ev = as_dense_float(X_eval)
        dists = pairwise_dissimilarity(X_ev, X_tr[medoid_pos], metric=metric)

    nearest_col = np.argmin(dists, axis=1)
    assigned = np.array([cluster_ids[j] for j in nearest_col])
    metric_name = metric if isinstance(metric, str) else getattr(metric, "__name__", "callable")
    return assigned, f"nearest_training_medoid ({metric_name})"


def _select_global_farthest_first(
    X_train: np.ndarray,
    k: int,
    *,
    metric: MetricSpec = "euclidean",
    sample_ids: Sequence[Any] | None = None,
) -> np.ndarray:
    """Deterministic partition-free k-representative baseline via farthest-first traversal.

    Starts from the global 1-medoid of the training set (deterministic tie-break) and
    iteratively adds the training observation with the largest minimum dissimilarity to
    the already selected representatives.
    """
    is_precomputed = isinstance(metric, str) and metric == "precomputed"
    X_arr = np.asarray(X_train, dtype=float) if is_precomputed else as_dense_float(X_train)
    n_train = len(X_arr)
    if k <= 0 or n_train == 0:
        return np.array([], dtype=int)
    k = min(int(k), n_train)
    ids_list = list(range(n_train)) if sample_ids is None else list(sample_ids)

    # First representative: global 1-medoid on all training samples.
    global_medoid = select_cluster_medoids(
        X_arr,
        np.zeros(n_train, dtype=int),
        metric=metric,
        sample_ids=ids_list,
    )
    first_pos = global_medoid.medoids[0].train_pos
    selected = [first_pos]
    if k == 1:
        return np.array(selected, dtype=int)

    if is_precomputed:
        min_dists = X_arr[:, first_pos].astype(float).copy()
    else:
        min_dists = pairwise_dissimilarity(
            X_arr, X_arr[first_pos : first_pos + 1], metric=metric
        ).ravel()
    min_dists[first_pos] = -1.0

    for _ in range(1, k):
        max_dist = float(np.max(min_dists))
        tol = 1e-12 * max(1.0, abs(max_dist))
        tied = np.flatnonzero(min_dists >= max_dist - tol)
        next_pos = int(
            min(tied, key=lambda idx: _deterministic_id_key(ids_list[int(idx)], int(idx)))
        )
        selected.append(next_pos)
        if is_precomputed:
            d_new = X_arr[:, next_pos].astype(float)
        else:
            d_new = pairwise_dissimilarity(
                X_arr, X_arr[next_pos : next_pos + 1], metric=metric
            ).ravel()
        min_dists = np.minimum(min_dists, d_new)
        for pos in selected:
            min_dists[pos] = -1.0

    return np.array(selected, dtype=int)


def _eval_to_subset_distances(
    view: EvaluationView,
    eval_indices: np.ndarray,
    rep_train_positions: np.ndarray,
) -> np.ndarray:
    """Compute distances from selected held-out rows to selected training rows in a view."""
    if len(eval_indices) == 0 or len(rep_train_positions) == 0:
        return np.empty((len(eval_indices), len(rep_train_positions)), dtype=float)
    if isinstance(view.metric, str) and view.metric == "precomputed":
        if view.D_eval_train is None:
            raise ValueError(f"View {view.name!r} has metric='precomputed' without D_eval_train.")
        return np.asarray(view.D_eval_train, dtype=float)[
            np.ix_(eval_indices, rep_train_positions)
        ]
    if view.X_eval is None or view.X_train is None:
        raise ValueError(f"View {view.name!r} requires X_train and X_eval.")
    return pairwise_dissimilarity(
        view.X_eval[eval_indices],
        view.X_train[rep_train_positions],
        metric=view.metric,
    )


def _summarize_distances(distances: np.ndarray) -> dict[str, float]:
    """Compute sample-level summary statistics (mean, median, p90, max)."""
    if len(distances) == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p90": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "p90": float(np.quantile(distances, 0.90)),
        "max": float(np.max(distances)),
    }


def _cluster_macro_stats(
    distances: np.ndarray,
    group_ids: np.ndarray,
) -> dict[str, float]:
    """Compute unweighted (macro) averages of per-group mean, median, and p90 distances."""
    if len(distances) == 0:
        return {
            "cluster_avg_mean": float("nan"),
            "cluster_avg_median": float("nan"),
            "cluster_avg_p90": float("nan"),
        }
    means, medians, p90s = [], [], []
    for gid in np.unique(group_ids):
        d_g = distances[group_ids == gid]
        if len(d_g) == 0:
            continue
        means.append(float(np.mean(d_g)))
        medians.append(float(np.median(d_g)))
        p90s.append(float(np.quantile(d_g, 0.90)))
    return {
        "cluster_avg_mean": float(np.mean(means)) if means else float("nan"),
        "cluster_avg_median": float(np.mean(medians)) if medians else float("nan"),
        "cluster_avg_p90": float(np.mean(p90s)) if p90s else float("nan"),
    }


def _relative_improvement_pct(candidate_val: float, baseline_val: float) -> float:
    """Percent distance reduction relative to baseline (positive = candidate is tighter)."""
    if not (np.isfinite(candidate_val) and np.isfinite(baseline_val)) or baseline_val <= 0:
        return float("nan")
    return float(100.0 * (baseline_val - candidate_val) / baseline_val)


def expand_excluded_feature_names(clustering_features: Sequence[str]) -> set[str]:
    """Expand clustering feature names to include both derived and raw source columns."""
    used: set[str] = set(clustering_features)
    for feat in list(used):
        used.update(_DERIVED_FEATURE_SOURCES.get(feat, ()))
    # Reverse check: if raw columns are used, derived columns built from them are not independent.
    for derived, sources in _DERIVED_FEATURE_SOURCES.items():
        if any(src in used for src in sources):
            used.add(derived)
    return used


def build_phase1_independent_views(
    df_train: pd.DataFrame,
    df_eval: pd.DataFrame,
    *,
    clustering_features: Sequence[str],
    include_posthoc_outcomes: bool = True,
    include_excluded_attributes: bool = True,
) -> list[EvaluationView]:
    """Build leakage-free independent evaluation views from Phase 1 DataFrames.

    All imputers, scalers, and encoders are fitted strictly on ``df_train``.
    Any feature overlapping with ``clustering_features`` (or derived from the same raw
    source columns) is automatically excluded so independent views never leak clustering
    inputs.
    """
    used_cols = expand_excluded_feature_names(clustering_features)
    views: list[EvaluationView] = []

    if include_posthoc_outcomes:
        outcome_cols = [
            c
            for c in (COL_ADR, COL_CANCEL)
            if c in df_train.columns and c in df_eval.columns and c not in used_cols
        ]
        if outcome_cols:
            pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            X_tr_out = as_dense_float(pipe.fit_transform(df_train[outcome_cols]))
            X_ev_out = as_dense_float(pipe.transform(df_eval[outcome_cols]))
            views.append(
                EvaluationView(
                    name="independent_posthoc_outcomes",
                    is_independent=True,
                    description=(
                        "Independent post-hoc booking outcomes excluded from clustering "
                        f"and tuning ({', '.join(outcome_cols)}; train-standardized Euclidean)."
                    ),
                    metric="euclidean",
                    X_train=X_tr_out,
                    X_eval=X_ev_out,
                    feature_names=tuple(outcome_cols),
                )
            )

    if include_excluded_attributes:
        candidate_num = [
            "TotalGuests",
            "IsRepeatedGuest",
            "HasPreviousCancellation",
            "HasPreviousBookings",
            "RequiredCarParkingSpaces",
        ]
        candidate_cat = [
            "MarketSegment",
            "Meal",
            "DepositType",
            "CustomerType",
            "ReservedRoomType",
        ]
        num_cols = [
            c
            for c in candidate_num
            if c in df_train.columns and c in df_eval.columns and c not in used_cols
        ]
        cat_cols = [
            c
            for c in candidate_cat
            if c in df_train.columns and c in df_eval.columns and c not in used_cols
        ]
        transformers = []
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    num_cols,
                )
            )
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "encoder",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    min_frequency=0.01,
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),
                    cat_cols,
                )
            )
        if transformers:
            ct = ColumnTransformer(transformers=transformers)
            X_tr_attr = as_dense_float(ct.fit_transform(df_train[num_cols + cat_cols]))
            X_ev_attr = as_dense_float(ct.transform(df_eval[num_cols + cat_cols]))
            views.append(
                EvaluationView(
                    name="independent_excluded_attributes",
                    is_independent=True,
                    description=(
                        "Independent pre-arrival booking/customer attributes excluded from "
                        f"clustering ({', '.join(num_cols + cat_cols)}; train-fitted Euclidean)."
                    ),
                    metric="euclidean",
                    X_train=X_tr_attr,
                    X_eval=X_ev_attr,
                    feature_names=tuple(num_cols + cat_cols),
                )
            )

    return views


def evaluate_representativeness(
    *,
    X_train_cluster: np.ndarray | None,
    X_eval_cluster: np.ndarray | None,
    train_labels: np.ndarray,
    eval_labels: np.ndarray,
    cluster_metric: MetricSpec = "euclidean",
    D_train_cluster: np.ndarray | None = None,
    D_eval_train_cluster: np.ndarray | None = None,
    sample_ids_train: Sequence[Any] | None = None,
    independent_views: Sequence[EvaluationView] = (),
    assignment_rule: str = "native_predict",
    uses_nearest_medoid_assignment: bool = False,
    noise_label: Any = -1,
    n_baseline_repeats: int = 20,
    seed: int = SEED,
    config_name: str = "candidate",
    model_name: str = "model",
    split_name: str = "validation",
    extra_metadata: dict[str, Any] | None = None,
) -> RepresentativenessResult:
    """Evaluate how well one training medoid per cluster represents held-out data.

    Always evaluates ``within_feature_space`` representativeness and additionally scores
    every view supplied in ``independent_views``. Compares the candidate medoid set
    against repeated seeded random-one-per-cluster selection and partition-free global
    k-representative baselines at the exact same representative count ``k``, split,
    evaluation distance, and eligible held-out sample set.
    """
    is_precomputed = isinstance(cluster_metric, str) and cluster_metric == "precomputed"
    train_arr = (
        np.asarray(D_train_cluster, dtype=float)
        if is_precomputed
        else as_dense_float(X_train_cluster)
    )
    eval_arr = None if is_precomputed else as_dense_float(X_eval_cluster)
    if is_precomputed and (D_train_cluster is None or D_eval_train_cluster is None):
        raise ValueError(
            "Both D_train_cluster and D_eval_train_cluster are required for metric='precomputed'."
        )

    tr_labels = np.asarray(train_labels)
    ev_labels = np.asarray(eval_labels)
    n_train = len(tr_labels)
    n_eval = len(ev_labels)

    medoid_sel = select_cluster_medoids(
        train_arr,
        tr_labels,
        metric=cluster_metric,
        sample_ids=sample_ids_train,
        noise_label=noise_label,
    )
    cluster_ids = medoid_sel.cluster_ids
    k = medoid_sel.n_representatives
    cid_to_col = {cid: col for col, cid in enumerate(cluster_ids)}

    # Eligible held-out samples: non-noise AND mapped to an active training cluster.
    ev_valid = _is_valid_label_mask(ev_labels, noise_label=noise_label)
    ev_in_active = np.array(
        [bool(ev_valid[i]) and (ev_labels[i] in cid_to_col) for i in range(n_eval)],
        dtype=bool,
    )
    eligible_eval_idx = np.flatnonzero(ev_in_active)
    n_eval_assigned = int(len(eligible_eval_idx))
    n_eval_unassigned = int(n_eval - n_eval_assigned)
    eval_assigned_frac = float(n_eval_assigned / n_eval) if n_eval > 0 else float("nan")

    assigned_cols = np.array(
        [cid_to_col[ev_labels[i]] for i in eligible_eval_idx], dtype=int
    )
    eligible_cluster_labels = ev_labels[eligible_eval_idx]

    # Build clustering-space view (always explicitly labeled within_feature_space).
    within_view = EvaluationView(
        name="within_feature_space",
        is_independent=False,
        description=(
            "Within-feature-space representativeness measured in the clustering space "
            f"under dissimilarity={medoid_sel.metric!r}."
        ),
        metric=cluster_metric,
        X_train=None if is_precomputed else train_arr,
        X_eval=None if is_precomputed else eval_arr,
        D_eval_train=D_eval_train_cluster if is_precomputed else None,
    )
    all_views: list[EvaluationView] = [within_view, *list(independent_views)]
    has_independent = any(v.is_independent for v in all_views)

    # Precompute cluster member indices in train for repeated random-one-per-cluster.
    tr_valid = _is_valid_label_mask(tr_labels, noise_label=noise_label)
    train_members_by_col = [
        np.flatnonzero(tr_valid & (tr_labels == cid)) for cid in cluster_ids
    ]

    medoid_positions = medoid_sel.train_positions
    rng = np.random.default_rng(seed)
    n_repeats = max(1, int(n_baseline_repeats))

    random_per_cluster_sets: list[np.ndarray] = []
    global_random_sets: list[np.ndarray] = []
    if k > 0:
        for _ in range(n_repeats):
            rpc = np.array(
                [int(rng.choice(members)) for members in train_members_by_col], dtype=int
            )
            random_per_cluster_sets.append(rpc)
            glob = np.sort(rng.choice(n_train, size=k, replace=False)).astype(int)
            global_random_sets.append(glob)
        global_ff_positions = _select_global_farthest_first(
            train_arr, k, metric=cluster_metric, sample_ids=sample_ids_train
        )
    else:
        global_ff_positions = np.array([], dtype=int)

    # Common nearest-representative assignments computed STRICTLY in clustering space
    # so independent evaluation views are never leaked during representative assignment.
    def _nearest_rep_columns(rep_positions: np.ndarray) -> np.ndarray:
        if len(eligible_eval_idx) == 0 or len(rep_positions) == 0:
            return np.array([], dtype=int)
        d_assign = _eval_to_subset_distances(within_view, eligible_eval_idx, rep_positions)
        return np.argmin(d_assign, axis=1).astype(int)

    medoid_nearest_cols = _nearest_rep_columns(medoid_positions)
    rpc_nearest_cols = [_nearest_rep_columns(rep) for rep in random_per_cluster_sets]
    global_rand_nearest_cols = [_nearest_rep_columns(rep) for rep in global_random_sets]
    global_ff_nearest_cols = _nearest_rep_columns(global_ff_positions)

    summary_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    per_cluster_rows: list[dict[str, Any]] = []
    extra = dict(extra_metadata or {})

    for view in all_views:
        # 1. Per-cluster diagnostic breakdown (assigned_cluster mode using candidate medoids).
        if k > 0 and n_eval_assigned > 0:
            d_medoid_mat = _eval_to_subset_distances(view, eligible_eval_idx, medoid_positions)
            assigned_dists = d_medoid_mat[np.arange(n_eval_assigned), assigned_cols]
            nearest_medoid_dists = d_medoid_mat[np.arange(n_eval_assigned), medoid_nearest_cols]
        else:
            assigned_dists = np.array([], dtype=float)
            nearest_medoid_dists = np.array([], dtype=float)

        n_missing_in_eval = 0
        for col, cid in enumerate(cluster_ids):
            rec = medoid_sel.medoids[cid]
            mask_c = assigned_cols == col
            d_c = assigned_dists[mask_c]
            eval_size_c = int(len(d_c))
            missing_c = eval_size_c == 0
            if missing_c:
                n_missing_in_eval += 1
            stats_c = _summarize_distances(d_c)

            if rec.is_singleton and missing_c:
                status = "singleton_and_missing_in_eval"
            elif rec.is_singleton:
                status = "singleton"
            elif missing_c:
                status = "missing_in_eval"
            else:
                status = "ok"

            per_cluster_rows.append(
                {
                    "config_name": config_name,
                    "model_name": model_name,
                    "split_name": split_name,
                    "view_name": view.name,
                    "is_independent_view": view.is_independent,
                    "eval_metric": view.metric_label(),
                    "cluster_id": cid,
                    "representative_id": rec.sample_id,
                    "representative_train_pos": rec.train_pos,
                    "train_size": rec.train_size,
                    "eval_size": eval_size_c,
                    "is_singleton": rec.is_singleton,
                    "missing_in_eval": missing_c,
                    "status": status,
                    "mean_distance": stats_c["mean"],
                    "median_distance": stats_c["median"],
                    "p90_distance": stats_c["p90"],
                    "max_distance": stats_c["max"],
                    "train_mean_intra_distance": (
                        rec.mean_intra_distance if not view.is_independent else float("nan")
                    ),
                    **extra,
                }
            )

        assigned_sw = _summarize_distances(assigned_dists)
        assigned_macro = _cluster_macro_stats(assigned_dists, eligible_cluster_labels)
        nearest_sw = _summarize_distances(nearest_medoid_dists)
        nearest_macro = _cluster_macro_stats(nearest_medoid_dists, medoid_nearest_cols)

        # 2. Repeated random-one-per-cluster baselines (both assigned_cluster & nearest_rep).
        rpc_assigned_sw_means, rpc_assigned_sw_medians, rpc_assigned_sw_p90s = [], [], []
        rpc_assigned_macro_means, rpc_assigned_macro_medians, rpc_assigned_macro_p90s = [], [], []
        rpc_nearest_sw_means, rpc_nearest_sw_medians, rpc_nearest_sw_p90s = [], [], []

        for rep_pos, near_cols in zip(random_per_cluster_sets, rpc_nearest_cols, strict=True):
            if n_eval_assigned > 0 and k > 0:
                d_mat = _eval_to_subset_distances(view, eligible_eval_idx, rep_pos)
                d_asg = d_mat[np.arange(n_eval_assigned), assigned_cols]
                d_nr = d_mat[np.arange(n_eval_assigned), near_cols]
                sw_a = _summarize_distances(d_asg)
                ma_a = _cluster_macro_stats(d_asg, eligible_cluster_labels)
                sw_n = _summarize_distances(d_nr)
            else:
                sw_a = _summarize_distances(np.array([], dtype=float))
                ma_a = _cluster_macro_stats(np.array([], dtype=float), np.array([], dtype=int))
                sw_n = sw_a

            rpc_assigned_sw_means.append(sw_a["mean"])
            rpc_assigned_sw_medians.append(sw_a["median"])
            rpc_assigned_sw_p90s.append(sw_a["p90"])
            rpc_assigned_macro_means.append(ma_a["cluster_avg_mean"])
            rpc_assigned_macro_medians.append(ma_a["cluster_avg_median"])
            rpc_assigned_macro_p90s.append(ma_a["cluster_avg_p90"])
            rpc_nearest_sw_means.append(sw_n["mean"])
            rpc_nearest_sw_medians.append(sw_n["median"])
            rpc_nearest_sw_p90s.append(sw_n["p90"])

        # 3. Partition-free global random k baseline (nearest_representative mode).
        gr_sw_means, gr_sw_medians, gr_sw_p90s = [], [], []
        for rep_pos, near_cols in zip(global_random_sets, global_rand_nearest_cols, strict=True):
            if n_eval_assigned > 0 and k > 0:
                d_mat = _eval_to_subset_distances(view, eligible_eval_idx, rep_pos)
                d_nr = d_mat[np.arange(n_eval_assigned), near_cols]
                sw_n = _summarize_distances(d_nr)
            else:
                sw_n = _summarize_distances(np.array([], dtype=float))
            gr_sw_means.append(sw_n["mean"])
            gr_sw_medians.append(sw_n["median"])
            gr_sw_p90s.append(sw_n["p90"])

        # 4. Partition-free deterministic global farthest-first baseline (nearest_rep mode).
        if n_eval_assigned > 0 and k > 0:
            d_ff_mat = _eval_to_subset_distances(view, eligible_eval_idx, global_ff_positions)
            d_ff = d_ff_mat[np.arange(n_eval_assigned), global_ff_nearest_cols]
            ff_sw = _summarize_distances(d_ff)
            ff_macro = _cluster_macro_stats(d_ff, global_ff_nearest_cols)
        else:
            ff_sw = _summarize_distances(np.array([], dtype=float))
            ff_macro = _cluster_macro_stats(np.array([], dtype=float), np.array([], dtype=int))

        def _nanmean(vals: list[float]) -> float:
            arr = np.asarray(vals, dtype=float)
            return float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else float("nan")

        def _nanstd(vals: list[float]) -> float:
            arr = np.asarray(vals, dtype=float)
            return float(np.nanstd(arr)) if np.any(np.isfinite(arr)) else float("nan")

        rpc_asg_mean = _nanmean(rpc_assigned_sw_means)
        rpc_asg_median = _nanmean(rpc_assigned_sw_medians)
        rpc_asg_p90 = _nanmean(rpc_assigned_sw_p90s)
        rpc_nr_mean = _nanmean(rpc_nearest_sw_means)
        rpc_nr_median = _nanmean(rpc_nearest_sw_medians)
        rpc_nr_p90 = _nanmean(rpc_nearest_sw_p90s)
        gr_nr_mean = _nanmean(gr_sw_means)
        gr_nr_median = _nanmean(gr_sw_medians)
        gr_nr_p90 = _nanmean(gr_sw_p90s)

        medoid_bias_note = (
            "Assignment uses nearest training medoids; within-feature-space distances "
            "favor those medoids by construction."
            if (uses_nearest_medoid_assignment and not view.is_independent)
            else ""
        )

        summary_rows.append(
            {
                "config_name": config_name,
                "model_name": model_name,
                "split_name": split_name,
                "view_name": view.name,
                "is_independent_view": view.is_independent,
                "independent_view_available": has_independent,
                "cluster_metric": medoid_sel.metric,
                "eval_metric": view.metric_label(),
                "assignment_rule": assignment_rule,
                "uses_nearest_medoid_assignment": bool(uses_nearest_medoid_assignment),
                "medoid_assignment_note": medoid_bias_note,
                "n_representatives": k,
                "n_train_total": medoid_sel.n_train_total,
                "n_train_assigned": medoid_sel.n_train_assigned,
                "n_train_noise": medoid_sel.n_train_noise,
                "train_assigned_fraction": medoid_sel.train_assigned_fraction,
                "n_singletons": medoid_sel.n_singletons,
                "n_eval_total": n_eval,
                "n_eval_assigned": n_eval_assigned,
                "n_eval_unassigned": n_eval_unassigned,
                "eval_assigned_fraction": eval_assigned_frac,
                "n_clusters_missing_in_eval": n_missing_in_eval,
                # Assigned-cluster representativeness (group diagnostic)
                "assigned_sample_weighted_mean": assigned_sw["mean"],
                "assigned_sample_weighted_median": assigned_sw["median"],
                "assigned_sample_weighted_p90": assigned_sw["p90"],
                "assigned_cluster_avg_mean": assigned_macro["cluster_avg_mean"],
                "assigned_cluster_avg_median": assigned_macro["cluster_avg_median"],
                "assigned_cluster_avg_p90": assigned_macro["cluster_avg_p90"],
                # Nearest-representative representativeness (fair set comparison)
                "nearest_rep_sample_weighted_mean": nearest_sw["mean"],
                "nearest_rep_sample_weighted_median": nearest_sw["median"],
                "nearest_rep_sample_weighted_p90": nearest_sw["p90"],
                "nearest_rep_cluster_avg_mean": nearest_macro["cluster_avg_mean"],
                # Matched-k baseline comparisons
                "baseline_random_per_cluster_assigned_mean": rpc_asg_mean,
                "baseline_random_per_cluster_assigned_median": rpc_asg_median,
                "baseline_random_per_cluster_assigned_p90": rpc_asg_p90,
                "baseline_random_per_cluster_nearest_mean": rpc_nr_mean,
                "baseline_random_per_cluster_nearest_median": rpc_nr_median,
                "baseline_global_random_nearest_mean": gr_nr_mean,
                "baseline_global_random_nearest_median": gr_nr_median,
                "baseline_global_random_nearest_p90": gr_nr_p90,
                "baseline_global_ff_nearest_mean": ff_sw["mean"],
                "baseline_global_ff_nearest_median": ff_sw["median"],
                "baseline_global_ff_nearest_p90": ff_sw["p90"],
                # Relative improvements (%) of medoids over matched-k baselines
                "gain_assigned_vs_random_per_cluster_pct": _relative_improvement_pct(
                    assigned_sw["mean"], rpc_asg_mean
                ),
                "gain_nearest_vs_random_per_cluster_pct": _relative_improvement_pct(
                    nearest_sw["mean"], rpc_nr_mean
                ),
                "gain_nearest_vs_global_random_pct": _relative_improvement_pct(
                    nearest_sw["mean"], gr_nr_mean
                ),
                "gain_nearest_vs_global_ff_pct": _relative_improvement_pct(
                    nearest_sw["mean"], ff_sw["mean"]
                ),
                **extra,
            }
        )

        # Long-format baseline table for clean plotting and side-by-side reporting.
        common_b = {
            "config_name": config_name,
            "model_name": model_name,
            "split_name": split_name,
            "view_name": view.name,
            "is_independent_view": view.is_independent,
            "n_representatives": k,
            "n_eval_assigned": n_eval_assigned,
            "eval_assigned_fraction": eval_assigned_frac,
            **extra,
        }
        baseline_rows.extend(
            [
                {
                    **common_b,
                    "scoring_mode": "assigned_cluster",
                    "selector": "cluster_medoids",
                    "n_repeats": 1,
                    "sample_weighted_mean": assigned_sw["mean"],
                    "sample_weighted_mean_sd": 0.0,
                    "sample_weighted_median": assigned_sw["median"],
                    "sample_weighted_median_sd": 0.0,
                    "sample_weighted_p90": assigned_sw["p90"],
                    "sample_weighted_p90_sd": 0.0,
                    "cluster_avg_mean": assigned_macro["cluster_avg_mean"],
                    "cluster_avg_median": assigned_macro["cluster_avg_median"],
                    "cluster_avg_p90": assigned_macro["cluster_avg_p90"],
                },
                {
                    **common_b,
                    "scoring_mode": "assigned_cluster",
                    "selector": "random_per_cluster",
                    "n_repeats": n_repeats,
                    "sample_weighted_mean": rpc_asg_mean,
                    "sample_weighted_mean_sd": _nanstd(rpc_assigned_sw_means),
                    "sample_weighted_median": rpc_asg_median,
                    "sample_weighted_median_sd": _nanstd(rpc_assigned_sw_medians),
                    "sample_weighted_p90": rpc_asg_p90,
                    "sample_weighted_p90_sd": _nanstd(rpc_assigned_sw_p90s),
                    "cluster_avg_mean": _nanmean(rpc_assigned_macro_means),
                    "cluster_avg_median": _nanmean(rpc_assigned_macro_medians),
                    "cluster_avg_p90": _nanmean(rpc_assigned_macro_p90s),
                },
                {
                    **common_b,
                    "scoring_mode": "nearest_representative",
                    "selector": "cluster_medoids",
                    "n_repeats": 1,
                    "sample_weighted_mean": nearest_sw["mean"],
                    "sample_weighted_mean_sd": 0.0,
                    "sample_weighted_median": nearest_sw["median"],
                    "sample_weighted_median_sd": 0.0,
                    "sample_weighted_p90": nearest_sw["p90"],
                    "sample_weighted_p90_sd": 0.0,
                    "cluster_avg_mean": nearest_macro["cluster_avg_mean"],
                    "cluster_avg_median": nearest_macro["cluster_avg_median"],
                    "cluster_avg_p90": nearest_macro["cluster_avg_p90"],
                },
                {
                    **common_b,
                    "scoring_mode": "nearest_representative",
                    "selector": "random_per_cluster",
                    "n_repeats": n_repeats,
                    "sample_weighted_mean": rpc_nr_mean,
                    "sample_weighted_mean_sd": _nanstd(rpc_nearest_sw_means),
                    "sample_weighted_median": rpc_nr_median,
                    "sample_weighted_median_sd": _nanstd(rpc_nearest_sw_medians),
                    "sample_weighted_p90": rpc_nr_p90,
                    "sample_weighted_p90_sd": _nanstd(rpc_nearest_sw_p90s),
                    "cluster_avg_mean": float("nan"),
                    "cluster_avg_median": float("nan"),
                    "cluster_avg_p90": float("nan"),
                },
                {
                    **common_b,
                    "scoring_mode": "nearest_representative",
                    "selector": "global_random",
                    "n_repeats": n_repeats,
                    "sample_weighted_mean": gr_nr_mean,
                    "sample_weighted_mean_sd": _nanstd(gr_sw_means),
                    "sample_weighted_median": gr_nr_median,
                    "sample_weighted_median_sd": _nanstd(gr_sw_medians),
                    "sample_weighted_p90": gr_nr_p90,
                    "sample_weighted_p90_sd": _nanstd(gr_sw_p90s),
                    "cluster_avg_mean": float("nan"),
                    "cluster_avg_median": float("nan"),
                    "cluster_avg_p90": float("nan"),
                },
                {
                    **common_b,
                    "scoring_mode": "nearest_representative",
                    "selector": "global_farthest_first",
                    "n_repeats": 1,
                    "sample_weighted_mean": ff_sw["mean"],
                    "sample_weighted_mean_sd": 0.0,
                    "sample_weighted_median": ff_sw["median"],
                    "sample_weighted_median_sd": 0.0,
                    "sample_weighted_p90": ff_sw["p90"],
                    "sample_weighted_p90_sd": 0.0,
                    "cluster_avg_mean": ff_macro["cluster_avg_mean"],
                    "cluster_avg_median": ff_macro["cluster_avg_median"],
                    "cluster_avg_p90": ff_macro["cluster_avg_p90"],
                },
            ]
        )

    return RepresentativenessResult(
        summary_df=pd.DataFrame(summary_rows),
        baseline_df=pd.DataFrame(baseline_rows),
        per_cluster_df=pd.DataFrame(per_cluster_rows),
        medoid_selection=medoid_sel,
        metadata={
            "config_name": config_name,
            "model_name": model_name,
            "split_name": split_name,
            "assignment_rule": assignment_rule,
            "uses_nearest_medoid_assignment": bool(uses_nearest_medoid_assignment),
            "independent_views": [v.name for v in all_views if v.is_independent],
            "views": {v.name: v.description for v in all_views},
        },
    )


def build_matched_k_comparison(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compare configurations side by side at matched representative counts ``k``.

    Ranks configurations sharing the exact same ``(split_name, view_name, n_representatives)``
    by ``nearest_rep_sample_weighted_mean`` (ascending = better) and computes the delta to
    the best configuration at that ``k``.
    """
    if summary_df.empty:
        return pd.DataFrame()

    df = summary_df.copy()
    group_cols = ["split_name", "view_name", "n_representatives"]
    counts = df.groupby(group_cols)["config_name"].transform("count")
    df["n_configs_at_k"] = counts
    matched = df[df["n_configs_at_k"] >= 2].copy()
    if matched.empty:
        return matched

    matched["rank_nearest_rep_at_k"] = (
        matched.groupby(group_cols)["nearest_rep_sample_weighted_mean"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    matched["rank_assigned_at_k"] = (
        matched.groupby(group_cols)["assigned_sample_weighted_mean"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    best_nearest = matched.groupby(group_cols)["nearest_rep_sample_weighted_mean"].transform(
        "min"
    )
    matched["delta_to_best_nearest_at_k"] = (
        matched["nearest_rep_sample_weighted_mean"] - best_nearest
    )
    return matched.sort_values(
        ["split_name", "view_name", "n_representatives", "rank_nearest_rep_at_k", "config_name"]
    ).reset_index(drop=True)


def nested_cv_select_and_evaluate(
    df: pd.DataFrame,
    candidate_configs: Sequence[dict[str, Any]],
    fit_and_assign_fn: Callable[
        [pd.DataFrame, pd.DataFrame, dict[str, Any]],
        dict[str, Any],
    ],
    *,
    build_independent_views_fn: Callable[
        [pd.DataFrame, pd.DataFrame], Sequence[EvaluationView]
    ]
    | None = None,
    outer_splits: int = 3,
    inner_splits: int = 2,
    selection_metric: str = "nearest_rep_sample_weighted_mean",
    n_baseline_repeats: int = 10,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run leakage-free nested CV where inner selection uses ONLY within-feature-space scores.

    Independent evaluation views (if provided via ``build_independent_views_fn``) are
    never passed to inner CV and are evaluated strictly on each outer held-out fold.

    ``fit_and_assign_fn(train_df, eval_df, config)`` must fit preprocessing and clustering
    strictly on ``train_df`` and return a dict with keys:
      ``X_train_cluster``, ``X_eval_cluster``, ``train_labels``, ``eval_labels``,
      ``cluster_metric``, ``assignment_rule``, ``uses_nearest_medoid_assignment``.
    """
    if not candidate_configs:
        raise ValueError("candidate_configs must be non-empty.")

    outer_cv = KFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    outer_rows: list[pd.DataFrame] = []
    inner_records: list[dict[str, Any]] = []

    for outer_fold, (outer_tr_idx, outer_va_idx) in enumerate(outer_cv.split(df), start=1):
        df_outer_tr = df.iloc[outer_tr_idx].reset_index(drop=True)
        df_outer_va = df.iloc[outer_va_idx].reset_index(drop=True)

        inner_cv = KFold(n_splits=inner_splits, shuffle=True, random_state=seed + outer_fold)
        best_cfg: dict[str, Any] | None = None
        best_score = float("inf")

        for cfg in candidate_configs:
            cfg_name = str(cfg.get("config_name", cfg))
            fold_scores: list[float] = []
            for inner_fold, (in_tr_idx, in_va_idx) in enumerate(
                inner_cv.split(df_outer_tr), start=1
            ):
                df_in_tr = df_outer_tr.iloc[in_tr_idx].reset_index(drop=True)
                df_in_va = df_outer_tr.iloc[in_va_idx].reset_index(drop=True)
                fitted = fit_and_assign_fn(df_in_tr, df_in_va, cfg)
                # Inner selection uses ONLY within-feature-space (no independent views!).
                res_in = evaluate_representativeness(
                    X_train_cluster=fitted["X_train_cluster"],
                    X_eval_cluster=fitted["X_eval_cluster"],
                    train_labels=fitted["train_labels"],
                    eval_labels=fitted["eval_labels"],
                    cluster_metric=fitted.get("cluster_metric", "euclidean"),
                    assignment_rule=fitted.get("assignment_rule", "native_predict"),
                    uses_nearest_medoid_assignment=bool(
                        fitted.get("uses_nearest_medoid_assignment", False)
                    ),
                    independent_views=(),
                    n_baseline_repeats=max(3, n_baseline_repeats // 2),
                    seed=seed + outer_fold * 100 + inner_fold,
                    config_name=cfg_name,
                    model_name=str(cfg.get("model_name", cfg_name)),
                    split_name=f"outer{outer_fold}_inner{inner_fold}",
                )
                score_val = float(res_in.summary_df.iloc[0][selection_metric])
                fold_scores.append(score_val)

            mean_inner = float(np.nanmean(fold_scores)) if fold_scores else float("nan")
            inner_records.append(
                {
                    "outer_fold": outer_fold,
                    "config_name": cfg_name,
                    "inner_mean_within_space_score": mean_inner,
                    "selection_metric": selection_metric,
                }
            )
            if np.isfinite(mean_inner) and mean_inner < best_score:
                best_score = mean_inner
                best_cfg = cfg

        if best_cfg is None:
            best_cfg = candidate_configs[0]

        fitted_outer = fit_and_assign_fn(df_outer_tr, df_outer_va, best_cfg)
        ind_views = (
            list(build_independent_views_fn(df_outer_tr, df_outer_va))
            if build_independent_views_fn is not None
            else []
        )
        res_outer = evaluate_representativeness(
            X_train_cluster=fitted_outer["X_train_cluster"],
            X_eval_cluster=fitted_outer["X_eval_cluster"],
            train_labels=fitted_outer["train_labels"],
            eval_labels=fitted_outer["eval_labels"],
            cluster_metric=fitted_outer.get("cluster_metric", "euclidean"),
            sample_ids_train=df_outer_tr.index.to_list(),
            independent_views=ind_views,
            assignment_rule=fitted_outer.get("assignment_rule", "native_predict"),
            uses_nearest_medoid_assignment=bool(
                fitted_outer.get("uses_nearest_medoid_assignment", False)
            ),
            n_baseline_repeats=n_baseline_repeats,
            seed=seed + outer_fold,
            config_name=str(best_cfg.get("config_name", "selected")),
            model_name=str(best_cfg.get("model_name", "selected")),
            split_name=f"outer_fold_{outer_fold}",
            extra_metadata={
                "outer_fold": outer_fold,
                "inner_selected_score": best_score,
            },
        )
        outer_rows.append(res_outer.summary_df)

    outer_df = pd.concat(outer_rows, ignore_index=True) if outer_rows else pd.DataFrame()
    inner_df = pd.DataFrame(inner_records)
    return outer_df, inner_df
