"""Standalone cluster profiling & interpretation script for Optuna-Tuned E-Means.

Loads the saved Optuna-tuned E-Means pipeline (`outputs/emeans_optuna/emeans_optuna_model.pkl`)
without retraining and generates:
  - Unsupervised validation & E-Means metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz,
    validation MSE/inertia, boundary margin tightness, EMA convergence metadata, and
    Train/Validation/Holdout share drift)
  - Detailed numerical, assignment-loss, and post-hoc business profiles (mean/median, revenue,
    cancel risk, and representative real bookings/medoids)
  - Centroid geometry, per-cluster MSE dispersion, borderline assignment margin, and pairwise
    inter-centroid Euclidean distance matrix
  - Categorical composition breakdowns (MarketSegment, Meal, ReservedRoomType,
    CustomerType, DistributionChannel, DepositType)
  - Train (70%) vs. Validation (20%) vs. Holdout (10%) share & outcome stability comparison
  - 7 publication-ready profiling figures (z-score heatmap, post-hoc ADR/cancel bars,
    numeric distributions, stacked categorical composition, split share stability,
    E-Means MSE/margin & centroid-distance heatmap, and 2D PCA + EMA convergence)
  - Plain-English Markdown persona & strategy report (`emeans_profile_summary.md`)

Intentionally does NOT modify any original model, preprocessing, or runner files.

Usage:
    python src/hotel_booking/clustering/profile_emeans.py
    python src/hotel_booking/clustering/profile_emeans.py --model <path-to-emeans-pkl>
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, SEED
from hotel_booking.clustering.model.emeans_model import EMeans
from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    build_preprocessor,
    load_phase1_data,
)

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "outputs" / "emeans_optuna" / "emeans_optuna_model.pkl"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "emeans_profiling"

CATEGORICAL_PROFILE_COLS = [
    "MarketSegment",
    "Meal",
    "ReservedRoomType",
    "CustomerType",
    "DistributionChannel",
    "DepositType",
]


@dataclass
class LoadedEMeansBundle:
    """Normalized read-only view over a saved E-Means artifact."""

    model_path: Path
    preprocessor: Any
    pca_model: Any | None
    emeans: EMeans
    feature_names: list[str]
    feature_space: str
    params: dict[str, Any]


def _load_emeans_bundle(
    model_path: Path,
    df_train_fallback: pd.DataFrame,
    feature_groups_fallback: Any,
) -> LoadedEMeansBundle:
    """Load a saved E-Means Pipeline, dict bundle, or bare estimator without retraining E-Means."""
    saved = joblib.load(model_path)
    if isinstance(saved, Pipeline):
        preprocessor = saved.named_steps["preprocessor"]
        pca_model = saved.named_steps.get("pca")
        emeans = saved.named_steps["emeans"]
        feature_names = list(feature_groups_fallback.all_features)
        feature_space = "pca" if pca_model is not None else "raw"
    elif isinstance(saved, dict) and "pipeline" in saved:
        pipe = saved["pipeline"]
        preprocessor = pipe.named_steps["preprocessor"]
        pca_model = pipe.named_steps.get("pca")
        emeans = pipe.named_steps["emeans"]
        feature_names = list(saved.get("feature_names", feature_groups_fallback.all_features))
        feature_space = "pca" if pca_model is not None else "raw"
    elif isinstance(saved, EMeans):
        preprocessor = build_preprocessor(feature_groups_fallback)
        preprocessor.fit(df_train_fallback[feature_groups_fallback.all_features])
        pca_model = None
        emeans = saved
        feature_names = list(feature_groups_fallback.all_features)
        feature_space = "raw"
    else:
        raise ValueError(
            f"Unsupported E-Means artifact format at {model_path}: type={type(saved).__name__}"
        )

    params = {
        "n_clusters": int(emeans.n_clusters),
        "batch_size": int(emeans.batch_size_),
        "decay": round(float(emeans.decay_), 6),
        "max_epochs": int(emeans.max_epochs),
        "n_steps": int(emeans.n_steps_),
        "n_revived": int(emeans.n_revived_),
    }
    return LoadedEMeansBundle(
        model_path=Path(model_path),
        preprocessor=preprocessor,
        pca_model=pca_model,
        emeans=emeans,
        feature_names=feature_names,
        feature_space=feature_space,
        params=params,
    )


def _transform_and_score(
    bundle: LoadedEMeansBundle, df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Transform bookings and compute E-Means labels, squared losses, and prediction latency."""
    X_raw = as_dense_float(bundle.preprocessor.transform(df))
    X_model = (
        as_dense_float(bundle.pca_model.transform(X_raw))
        if bundle.pca_model is not None
        else X_raw
    )
    t0 = time.perf_counter()
    labels, sq_losses = bundle.emeans.predict_with_loss(X_model)
    pred_sec = time.perf_counter() - t0
    return X_raw, X_model, labels, sq_losses, pred_sec


def _compute_boundary_margins(
    X_model: np.ndarray, centers: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute nearest distance, second-nearest cluster, and relative margin (d2 - d1) / d2."""
    dists = cdist(X_model, centers, metric="euclidean")
    order = np.argsort(dists, axis=1)
    d1 = dists[np.arange(len(X_model)), order[:, 0]]
    d2 = dists[np.arange(len(X_model)), order[:, 1]]
    second_nearest = order[:, 1]
    margin = np.where(d2 > 1e-12, (d2 - d1) / d2, 0.0)
    return d1, second_nearest, margin


def _assign_persona(row: pd.Series) -> tuple[str, str]:
    """Derive a concise business persona name & strategy note from cluster characteristics."""
    lead = float(row["LeadTime_mean"])
    nights = float(row["TotalNights_mean"])
    wknd = float(row["HasWeekend_pct"])
    req = float(row["HasSpecialReq_pct"])

    if lead < 25:
        if wknd >= 50:
            return (
                "Last-Minute Weekend Getaways",
                "Lowest cancellation risk (~12%) on short-notice weekend stays; drive incremental "
                "revenue with mobile express check-in and weekend add-ons.",
            )
        return (
            "Last-Minute Short Weekday",
            "Urgent ~1-2 night weekday/transit trips with very low cancellation risk; preserve "
            "flexible direct rates and corporate/mobile fast-track check-in.",
        )

    if wknd >= 50:
        if nights >= 3.5:
            stay_label = "Long Weekend"
        elif nights < 2.2:
            stay_label = "Short Weekend"
        else:
            stay_label = "Weekend"
    else:
        stay_label = "Weekday"

    if req >= 50:
        return (
            f"Engaged Advance {stay_label}",
            "Highest ADR & strong guest commitment (~24% cancel vs ~46% unengaged); protect "
            "revenue via pre-arrival request confirmation and loyalty perks.",
        )
    return (
        f"High-Risk Advance {stay_label}",
        "Booked ~2.5-3.5 months ahead with few/no requests (~41-46% cancel rate); apply tiered "
        "deposit rules, pre-arrival reconfirmation nudges, and overbooking buffers.",
    )


def _disambiguate_personas(personas: list[str]) -> list[str]:
    """Ensure every cluster gets a unique persona label."""
    counts: dict[str, int] = {}
    for p in personas:
        counts[p] = counts.get(p, 0) + 1
    seen: dict[str, int] = {}
    unique_names: list[str] = []
    for p in personas:
        if counts[p] == 1:
            unique_names.append(p)
        else:
            seen[p] = seen.get(p, 0) + 1
            unique_names.append(f"{p} ({seen[p]})")
    return unique_names


def _build_numeric_profile(
    df_eval: pd.DataFrame,
    labels: np.ndarray,
    sq_losses: np.ndarray,
    d1: np.ndarray,
    margins: np.ndarray,
    borderline_margin: float = 0.15,
) -> pd.DataFrame:
    """Compute comprehensive numerical, centroid-loss, and post-hoc business metrics."""
    d = df_eval.copy().reset_index(drop=True)
    d["Cluster"] = labels
    d["EstimatedRevenue"] = d["ADR"] * d["TotalNights"]
    d["SqLoss"] = sq_losses
    d["DistCentroid"] = d1
    d["Margin"] = margins
    d["IsBorderline"] = (margins < borderline_margin).astype(float)

    agg_spec: dict[str, tuple[str, Any]] = {
        "n_bookings": ("Cluster", "size"),
        "LeadTime_mean": ("LeadTime", "mean"),
        "LeadTime_median": ("LeadTime", "median"),
        "TotalNights_mean": ("TotalNights", "mean"),
        "TotalNights_median": ("TotalNights", "median"),
        "WeekendNights_mean": ("StaysInWeekendNights", "mean"),
        "WeekNights_mean": ("StaysInWeekNights", "mean"),
        "HasWeekend_pct": ("HasWeekend", lambda s: 100.0 * s.mean()),
        "HasSpecialReq_pct": ("HasSpecialReq", lambda s: 100.0 * s.mean()),
        "SpecialRequests_mean": ("TotalOfSpecialRequests", "mean"),
        "TotalGuests_mean": ("TotalGuests", "mean"),
        "HasChildren_pct": ("Children", lambda s: 100.0 * (s.fillna(0) > 0).mean()),
    }
    if "IsRepeatedGuest" in d.columns:
        agg_spec["RepeatedGuest_pct"] = ("IsRepeatedGuest", lambda s: 100.0 * s.mean())
    if "HasPreviousCancellation" in d.columns:
        agg_spec["PrevCancel_pct"] = ("HasPreviousCancellation", lambda s: 100.0 * s.mean())
    if "RequiredCarParkingSpaces" in d.columns:
        agg_spec["ParkingReq_pct"] = ("RequiredCarParkingSpaces", lambda s: 100.0 * (s > 0).mean())
    if "BookingChanges" in d.columns:
        agg_spec["BookingChanges_mean"] = ("BookingChanges", "mean")

    agg_spec.update(
        {
            "mse_loss_mean": ("SqLoss", "mean"),
            "dist_to_centroid_mean": ("DistCentroid", "mean"),
            "mean_margin": ("Margin", "mean"),
            "borderline_margin_pct": ("IsBorderline", lambda s: 100.0 * s.mean()),
            "ADR_mean_posthoc": ("ADR", "mean"),
            "ADR_median_posthoc": ("ADR", "median"),
            "EstRevenue_mean_posthoc": ("EstimatedRevenue", "mean"),
            "CancelRate_pct_posthoc": ("IsCanceled", lambda s: 100.0 * s.mean()),
        }
    )

    agg = d.groupby("Cluster").agg(**agg_spec)
    agg.insert(1, "share_pct", 100.0 * agg["n_bookings"] / len(d))

    for col in ("MarketSegment", "Meal", "ReservedRoomType", "CustomerType", "DepositType"):
        if col in d.columns:
            top_cat = d.groupby("Cluster")[col].agg(
                lambda s: (
                    f"{s.value_counts().index[0]} "
                    f"({100.0 * s.value_counts(normalize=True).iloc[0]:.0f}%)"
                )
            )
            agg[f"Top_{col}"] = top_cat

    agg = agg.reset_index()
    raw_personas, strategies = [], []
    for _, row in agg.iterrows():
        p_name, strat = _assign_persona(row)
        raw_personas.append(p_name)
        strategies.append(strat)
    agg.insert(1, "Persona", _disambiguate_personas(raw_personas))
    agg["BusinessStrategy"] = strategies

    for col in agg.columns:
        if pd.api.types.is_float_dtype(agg[col]):
            digits = 4 if col in ("mse_loss_mean", "dist_to_centroid_mean", "mean_margin") else 2
            agg[col] = agg[col].round(digits)
    return agg


def _build_centroid_geometry(
    labels: np.ndarray,
    sq_losses: np.ndarray,
    d1: np.ndarray,
    second_nearest: np.ndarray,
    margins: np.ndarray,
    centers: np.ndarray,
    persona_map: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize E-Means centroid dispersion, boundary margins, and pairwise centroid distances."""
    k = len(centers)
    pair_dists = cdist(centers, centers, metric="euclidean")
    rows: list[dict[str, Any]] = []

    for cid in range(k):
        mask = labels == cid
        if not np.any(mask):
            continue
        sub_loss = sq_losses[mask]
        sub_d1 = d1[mask]
        sub_margin = margins[mask]
        sub_second = second_nearest[mask]

        # Most frequent runner-up centroid among bookings assigned to cid
        uniq_s, cnt_s = np.unique(sub_second, return_counts=True)
        top_neighbor = int(uniq_s[int(np.argmax(cnt_s))])
        top_neighbor_pct = float(100.0 * cnt_s.max() / cnt_s.sum())

        other_dists = pair_dists[cid].copy()
        other_dists[cid] = np.inf
        closest_center_id = int(np.argmin(other_dists))
        closest_center_dist = float(other_dists[closest_center_id])

        rows.append(
            {
                "Cluster": int(cid),
                "Persona": persona_map.get(cid, f"Cluster {cid}"),
                "n_bookings": int(mask.sum()),
                "mse_loss_mean": round(float(sub_loss.mean()), 4),
                "sq_loss_median": round(float(np.median(sub_loss)), 4),
                "sq_loss_p90": round(float(np.quantile(sub_loss, 0.90)), 4),
                "dist_to_centroid_mean": round(float(sub_d1.mean()), 4),
                "mean_margin": round(float(sub_margin.mean()), 4),
                "borderline_lt15_pct": round(float(100.0 * (sub_margin < 0.15).mean()), 2),
                "top_runnerup_cluster": top_neighbor,
                "top_runnerup_persona": persona_map.get(top_neighbor, f"Cluster {top_neighbor}"),
                "top_runnerup_share_pct": round(top_neighbor_pct, 2),
                "closest_centroid_id": closest_center_id,
                "closest_centroid_dist": round(closest_center_dist, 4),
            }
        )

    dist_df = pd.DataFrame(
        np.round(pair_dists, 3),
        index=[f"C{i}" for i in range(k)],
        columns=[f"C{j}" for j in range(k)],
    )
    dist_df.index.name = "Cluster"
    return pd.DataFrame(rows), dist_df


def _find_cluster_medoids(
    X_model: np.ndarray,
    df_eval: pd.DataFrame,
    labels: np.ndarray,
    sq_losses: np.ndarray,
    centers: np.ndarray,
) -> pd.DataFrame:
    """Find the real validation booking closest to each finalized E-Means centroid."""
    rows: list[dict[str, Any]] = []
    df_reset = df_eval.reset_index(drop=True)

    for cid in range(len(centers)):
        idx = np.where(labels == cid)[0]
        if len(idx) == 0:
            continue
        dists = cdist(X_model[idx], centers[cid : cid + 1], metric="euclidean").ravel()
        best_i = int(idx[int(np.argmin(dists))])
        rec = df_reset.iloc[best_i]
        rows.append(
            {
                "Cluster": int(cid),
                "medoid_val_index": best_i,
                "medoid_sq_loss": round(float(sq_losses[best_i]), 4),
                "medoid_dist_to_centroid": round(float(np.sqrt(sq_losses[best_i])), 4),
                "medoid_LeadTime": int(rec["LeadTime"]),
                "medoid_TotalNights": int(rec["TotalNights"]),
                "medoid_TotalGuests": int(rec["TotalGuests"]),
                "medoid_HasWeekend": int(rec["HasWeekend"]),
                "medoid_SpecialRequests": int(rec["TotalOfSpecialRequests"]),
                "medoid_MarketSegment": str(rec.get("MarketSegment", "")),
                "medoid_Meal": str(rec.get("Meal", "")),
                "medoid_RoomType": str(rec.get("ReservedRoomType", "")),
                "medoid_ADR_posthoc": round(float(rec["ADR"]), 2),
                "medoid_IsCanceled_posthoc": int(rec["IsCanceled"]),
            }
        )
    return pd.DataFrame(rows)


def _build_categorical_tables(
    df_eval: pd.DataFrame, labels: np.ndarray
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute row-percentage cross-tabulations for key categorical booking fields."""
    d = df_eval.copy().reset_index(drop=True)
    d["Cluster"] = labels
    long_rows: list[dict[str, Any]] = []
    tables: dict[str, pd.DataFrame] = {}

    for col in CATEGORICAL_PROFILE_COLS:
        if col not in d.columns:
            continue
        ct = (pd.crosstab(d["Cluster"], d[col], normalize="index") * 100.0).round(2)
        tables[col] = ct
        for cid, row in ct.iterrows():
            for cat_val, pct in row.items():
                long_rows.append(
                    {
                        "Cluster": int(cid),
                        "feature": col,
                        "category": str(cat_val),
                        "share_pct": float(pct),
                    }
                )
    return pd.DataFrame(long_rows), tables


def _build_stability_table(
    df_train: pd.DataFrame,
    train_labels: np.ndarray,
    train_losses: np.ndarray,
    df_val: pd.DataFrame,
    val_labels: np.ndarray,
    val_losses: np.ndarray,
    df_holdout: pd.DataFrame,
    holdout_labels: np.ndarray,
    persona_map: dict[int, str],
) -> tuple[pd.DataFrame, float, float]:
    """Compare cluster shares, MSE loss, and post-hoc outcomes across Train/Val/Holdout."""
    all_ids = sorted(
        set(np.unique(train_labels))
        .union(set(np.unique(val_labels)))
        .union(set(np.unique(holdout_labels)))
    )
    rows: list[dict[str, Any]] = []
    tr_shares, va_shares, ho_shares = [], [], []

    for cid in all_ids:
        tr_m = train_labels == cid
        va_m = val_labels == cid
        ho_m = holdout_labels == cid
        tr_s = float(100.0 * tr_m.mean())
        va_s = float(100.0 * va_m.mean())
        ho_s = float(100.0 * ho_m.mean())
        tr_shares.append(tr_s / 100.0)
        va_shares.append(va_s / 100.0)
        ho_shares.append(ho_s / 100.0)
        rows.append(
            {
                "Cluster": int(cid),
                "Persona": persona_map.get(int(cid), f"Cluster {cid}"),
                "train_share_pct": round(tr_s, 2),
                "val_share_pct": round(va_s, 2),
                "holdout_share_pct": round(ho_s, 2),
                "val_minus_train_pct": round(va_s - tr_s, 2),
                "holdout_minus_train_pct": round(ho_s - tr_s, 2),
                "train_mse_loss": round(float(train_losses[tr_m].mean()), 4)
                if tr_m.any()
                else np.nan,
                "val_mse_loss": round(float(val_losses[va_m].mean()), 4) if va_m.any() else np.nan,
                "train_LeadTime": (
                    round(float(df_train.loc[tr_m, "LeadTime"].mean()), 2)
                    if tr_m.any()
                    else np.nan
                ),
                "val_LeadTime": (
                    round(float(df_val.loc[va_m, "LeadTime"].mean()), 2) if va_m.any() else np.nan
                ),
                "train_ADR_posthoc": (
                    round(float(df_train.loc[tr_m, "ADR"].mean()), 2) if tr_m.any() else np.nan
                ),
                "val_ADR_posthoc": (
                    round(float(df_val.loc[va_m, "ADR"].mean()), 2) if va_m.any() else np.nan
                ),
                "train_CancelPct_posthoc": (
                    round(float(100.0 * df_train.loc[tr_m, "IsCanceled"].mean()), 2)
                    if tr_m.any()
                    else np.nan
                ),
                "val_CancelPct_posthoc": (
                    round(float(100.0 * df_val.loc[va_m, "IsCanceled"].mean()), 2)
                    if va_m.any()
                    else np.nan
                ),
                "holdout_CancelPct_posthoc": (
                    round(float(100.0 * df_holdout.loc[ho_m, "IsCanceled"].mean()), 2)
                    if ho_m.any()
                    else np.nan
                ),
            }
        )

    tv_val = float(0.5 * np.abs(np.array(va_shares) - np.array(tr_shares)).sum())
    tv_holdout = float(0.5 * np.abs(np.array(ho_shares) - np.array(tr_shares)).sum())
    return pd.DataFrame(rows), tv_val, tv_holdout


def _plot_zscore_heatmap(profile_df: pd.DataFrame, out_path: Path) -> None:
    """Plot standardized (z-score) cluster profile heatmap across behavioral + post-hoc metrics."""
    cols = [
        ("LeadTime_mean", "Lead Time"),
        ("TotalNights_mean", "Total Nights"),
        ("HasWeekend_pct", "Weekend %"),
        ("HasSpecialReq_pct", "Special Req %"),
        ("TotalGuests_mean", "Total Guests"),
        ("HasChildren_pct", "Children %"),
        ("mse_loss_mean", "MSE Loss"),
        ("ADR_mean_posthoc", "ADR (post-hoc)"),
        ("EstRevenue_mean_posthoc", "Est. Rev (post-hoc)"),
        ("CancelRate_pct_posthoc", "Cancel % (post-hoc)"),
    ]
    mat = profile_df[[c for c, _ in cols]].to_numpy(dtype=float)
    stds = mat.std(axis=0)
    z = (mat - mat.mean(axis=0)) / np.where(stds > 0, stds, 1.0)

    row_labels = [
        f"C{int(r.Cluster)}: {r.Persona} ({r.share_pct:.1f}%)" for r in profile_df.itertuples()
    ]
    col_labels = [lbl for _, lbl in cols]

    fig_h = max(5.2, 0.64 * len(profile_df) + 1.4)
    fig, ax = plt.subplots(figsize=(13.2, fig_h))
    im = ax.imshow(z, cmap="RdBu_r", vmin=-2.0, vmax=2.0, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=28, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            raw_val = mat[i, j]
            txt = f"{raw_val:.1f}" if abs(raw_val) >= 10 else f"{raw_val:.2f}"
            color = "white" if abs(z[i, j]) > 1.15 else "black"
            ax.text(
                j, i, txt, ha="center", va="center", color=color, fontsize=8.4, fontweight="bold"
            )

    ax.set_title("E-Means Cluster Profile Heatmap (Colors = Z-Score, Numbers = Actual Means)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Z-score relative to cluster average")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_posthoc_outcomes(
    profile_df: pd.DataFrame, overall_adr: float, overall_cancel: float, out_path: Path
) -> None:
    """Side-by-side post-hoc Cancellation Rate and Mean ADR per E-Means cluster."""
    labels = [f"C{int(r.Cluster)}\n{r.Persona}" for r in profile_df.itertuples()]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.5))

    ax = axes[0]
    vals = profile_df["CancelRate_pct_posthoc"].to_numpy()
    colors = [
        "#d9534f" if v > overall_cancel + 5 else "#5cb85c" if v < overall_cancel - 5 else "#5bc0de"
        for v in vals
    ]
    bars = ax.bar(x, vals, color=colors, edgecolor="black", alpha=0.88)
    ax.axhline(
        overall_cancel, ls="--", color="black", lw=1.5, label=f"Overall Avg ({overall_cancel:.1f}%)"
    )
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("Cancellation Rate (%)")
    ax.set_title("E-Means Post-Hoc Cancellation Rate by Cluster")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    adrs = profile_df["ADR_mean_posthoc"].to_numpy()
    bars = ax.bar(x, adrs, color="steelblue", edgecolor="black", alpha=0.88)
    ax.axhline(
        overall_adr, ls="--", color="crimson", lw=1.5, label=f"Overall Avg (€{overall_adr:.1f})"
    )
    for b, v in zip(bars, adrs):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.5,
            f"€{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0},
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("Mean ADR (€)")
    ax.set_title("E-Means Post-Hoc Mean ADR by Cluster")
    ax.set_ylim(0, max(adrs) * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_numeric_boxplots(
    df_val: pd.DataFrame, labels: np.ndarray, cluster_ids: list[int], out_path: Path
) -> None:
    """Boxplots of LeadTime, TotalNights, and post-hoc ADR across E-Means clusters."""
    d = df_val.copy().reset_index(drop=True)
    d["Cluster"] = labels

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))
    specs = [
        ("LeadTime", "Lead Time (days)", 365),
        ("TotalNights", "Total Nights", 12),
        ("ADR", "ADR (€, post-hoc)", 260),
    ]
    for ax, (col, title, ymax) in zip(axes, specs):
        data = [d.loc[d["Cluster"] == c, col].dropna().to_numpy() for c in cluster_ids]
        ax.boxplot(
            data, tick_labels=[f"C{c}" for c in cluster_ids], showfliers=False, patch_artist=True
        )
        ax.set_title(title)
        ax.set_xlabel("Cluster")
        ax.set_ylim(bottom=0, top=ymax)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("E-Means Cluster Feature Distributions (Validation Set, fliers hidden)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_categorical_composition(cat_tables: dict[str, pd.DataFrame], out_path: Path) -> None:
    """Stacked 100% bar charts for MarketSegment, Meal, ReservedRoomType, CustomerType."""
    plot_cols = [
        c for c in ("MarketSegment", "Meal", "ReservedRoomType", "CustomerType") if c in cat_tables
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    for ax, col in zip(axes.ravel(), plot_cols):
        ct = cat_tables[col].copy()
        top_cats = ct.mean(axis=0).sort_values(ascending=False).index[:4].tolist()
        plot_df = ct[top_cats].copy()
        if len(ct.columns) > 4:
            other_cols = [c for c in ct.columns if c not in top_cats]
            plot_df["Other"] = ct[other_cols].sum(axis=1)
        plot_df.index = [f"C{c}" for c in plot_df.index]
        plot_df.plot(
            kind="bar", stacked=True, ax=ax, colormap="Set2", edgecolor="black", linewidth=0.4
        )
        ax.set_title(f"{col} Breakdown by E-Means Cluster (%)")
        ax.set_ylabel("Share (%)")
        ax.set_xlabel("Cluster")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.0))
        ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_train_val_stability(
    stability_df: pd.DataFrame, tv_val: float, tv_holdout: float, out_path: Path
) -> None:
    """Grouped bar chart comparing Train (70%), Validation (20%), and Holdout (10%) shares."""
    x = np.arange(len(stability_df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    ax.bar(
        x - w,
        stability_df["train_share_pct"],
        width=w,
        label="Train (70%)",
        color="steelblue",
        edgecolor="black",
    )
    ax.bar(
        x,
        stability_df["val_share_pct"],
        width=w,
        label="Validation (20%)",
        color="darkorange",
        edgecolor="black",
    )
    ax.bar(
        x + w,
        stability_df["holdout_share_pct"],
        width=w,
        label="Holdout (10%)",
        color="#5cb85c",
        edgecolor="black",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"C{int(r.Cluster)}\n{r.Persona}" for r in stability_df.itertuples()],
        rotation=22,
        ha="right",
        fontsize=8,
    )
    ax.set_ylabel("Cluster Share (%)")
    ax.set_title(
        f"E-Means Cluster Share Stability Across Splits "
        f"(Val TV Drift = {tv_val:.4f}, Holdout TV Drift = {tv_holdout:.4f})"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_loss_and_centroid_distances(
    geom_df: pd.DataFrame, dist_df: pd.DataFrame, overall_mse: float, out_path: Path
) -> None:
    """E-Means-specific chart: per-cluster MSE & borderline margin + pairwise centroid distances."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))

    ax = axes[0]
    x = np.arange(len(geom_df))
    mses = geom_df["mse_loss_mean"].to_numpy()
    bords = geom_df["borderline_lt15_pct"].to_numpy()

    bars = ax.bar(x, mses, width=0.52, color="#2b6cb0", edgecolor="black", alpha=0.88, label="MSE")
    ax.axhline(
        overall_mse, ls="--", color="crimson", lw=1.5, label=f"Overall Val MSE ({overall_mse:.3f})"
    )
    for b, v in zip(bars, mses):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.04,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"C{int(r.Cluster)}\n{r.Persona}" for r in geom_df.itertuples()],
        rotation=24,
        ha="right",
        fontsize=8,
    )
    ax.set_ylabel("Mean Squared Assignment Loss (MSE)")
    ax.set_ylim(0, max(mses) * 1.24)
    ax.set_title("E-Means Cluster Dispersion (MSE) & Borderline Margin Share")
    ax.grid(axis="y", alpha=0.25)

    ax_r = ax.twinx()
    ax_r.plot(
        x,
        bords,
        "o--",
        color="#dd6b20",
        lw=2.0,
        markersize=6.5,
        label="Borderline Margin < 0.15 (%)",
    )
    ax_r.set_ylabel("Borderline Bookings (margin < 0.15, %)", color="#dd6b20")
    ax_r.tick_params(axis="y", labelcolor="#dd6b20")
    ax_r.set_ylim(0, max(max(bords) * 1.28, 10.0))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    ax2 = axes[1]
    mat = dist_df.to_numpy(dtype=float)
    im = ax2.imshow(mat, cmap="viridis_r", aspect="auto")
    ax2.set_xticks(np.arange(len(dist_df.columns)))
    ax2.set_xticklabels(dist_df.columns, fontsize=9)
    ax2.set_yticks(np.arange(len(dist_df.index)))
    ax2.set_yticklabels(dist_df.index, fontsize=9)
    ax2.set_title("Pairwise Euclidean Distance Between E-Means Centroids")
    max_d = float(mat.max()) if mat.size else 1.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val > 0.55 * max_d else "black"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.2)
    cbar = fig.colorbar(im, ax=ax2, shrink=0.85)
    cbar.set_label("Euclidean Distance (Standardized Feature Space)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_pca_and_convergence(
    X_val_model: np.ndarray,
    labels: np.ndarray,
    emeans: EMeans,
    persona_map: dict[int, str],
    out_path: Path,
) -> None:
    """Two-panel plot: 2D PCA validation clusters with centroids + EMA convergence curve."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: 2D PCA projection of validation bookings and finalized E-Means centroids
    ax = axes[0]
    if X_val_model.shape[1] == 2:
        X_2d = X_val_model
        C_2d = emeans.cluster_centers_
        x_lbl, y_lbl = "Dim 1", "Dim 2"
    else:
        pca = PCA(n_components=2, random_state=SEED)
        X_2d = pca.fit_transform(X_val_model)
        C_2d = pca.transform(emeans.cluster_centers_)
        ev = pca.explained_variance_ratio_ * 100.0
        x_lbl, y_lbl = f"PC1 ({ev[0]:.1f}% var)", f"PC2 ({ev[1]:.1f}% var)"

    cmap = plt.get_cmap("tab10")
    for cid in range(int(emeans.n_clusters)):
        mask = labels == cid
        color = cmap(cid % 10)
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=9,
            alpha=0.40,
            color=color,
            label=f"C{cid}: {persona_map.get(cid, f'Cluster {cid}')}",
        )
        ax.scatter(
            C_2d[cid, 0],
            C_2d[cid, 1],
            color="black",
            marker="X",
            s=115,
            edgecolor="white",
            linewidth=1.1,
            zorder=5,
        )
        ax.text(
            C_2d[cid, 0] + 0.05,
            C_2d[cid, 1] + 0.05,
            f"C{cid}",
            fontsize=9,
            fontweight="bold",
            color="black",
            zorder=6,
        )
    ax.set_xlabel(x_lbl)
    ax.set_ylabel(y_lbl)
    ax.set_title(f"E-Means Validation Clusters in 2D PCA Space (k={emeans.n_clusters})")
    ax.legend(fontsize=7.6, loc="lower left", markerscale=1.8, framealpha=0.88)
    ax.grid(alpha=0.2)

    # Right: EMA loss trajectory across epochs + last-epoch finalized mean
    ax2 = axes[1]
    epochs = np.arange(1, len(emeans.loss_history_) + 1)
    ax2.plot(epochs, emeans.loss_history_, "o-", lw=2.0, color="steelblue", label="EMA Centroids")
    ax2.scatter(
        epochs[-1] + 1,
        emeans.finalization_loss_,
        color="darkorange",
        marker="D",
        s=85,
        edgecolor="black",
        zorder=5,
        label=f"Finalized Mean ({emeans.finalization_loss_:.4f})",
    )
    ax2.set_xticks([*epochs, epochs[-1] + 1])
    ax2.set_xticklabels([*(str(e) for e in epochs), "Finalized"])
    ax2.set_xlabel("Training Epoch / Finalization")
    ax2.set_ylabel("Fixed-Sample Training MSE")
    ax2.set_title(
        f"E-Means Convergence (batch={emeans.batch_size_}, "
        f"decay={emeans.decay_:.3f}, steps={emeans.n_steps_})"
    )
    ax2.legend()
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_summary(
    bundle: LoadedEMeansBundle,
    metrics: dict[str, Any],
    profile_df: pd.DataFrame,
    medoid_df: pd.DataFrame,
    geom_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write a clean, human-readable Markdown persona & E-Means diagnostic report."""
    merged = (
        profile_df.merge(medoid_df, on="Cluster", how="left")
        .merge(
            geom_df[
                [
                    "Cluster",
                    "sq_loss_p90",
                    "top_runnerup_cluster",
                    "top_runnerup_persona",
                    "top_runnerup_share_pct",
                    "closest_centroid_id",
                    "closest_centroid_dist",
                ]
            ],
            on="Cluster",
            how="left",
        )
    )

    lines = [
        "# Optuna-Tuned E-Means Clustering — Cluster Profile Report",
        "",
        f"- **Saved Artifact:** `{bundle.model_path.name}` *(loaded directly, zero retraining)*",
        f"- **E-Means Hyperparameters:** `{bundle.params}`",
        f"- **Clustering Features:** `{bundle.feature_names}` (space: `{bundle.feature_space}`)",
        (
            f"- **Validation Set Metrics (n = {int(profile_df['n_bookings'].sum()):,}):** "
            f"Silhouette = **`{metrics['val_silhouette']:.4f}`**, "
            f"Davies-Bouldin = **`{metrics['val_davies_bouldin']:.4f}`**, "
            f"Calinski-Harabasz = **`{metrics['val_calinski_harabasz']:.2f}`**, "
            f"Val MSE = **`{metrics['val_mean_squared_loss']:.4f}`** "
            f"(Val Inertia = `{metrics['val_inertia']:.1f}`)."
        ),
        (
            f"- **E-Means Training & Speed Diagnostics:** "
            f"Finalized Train Checkpoint MSE = **`{metrics['train_finalization_loss']:.4f}`**, "
            f"EMA Steps = `{metrics['n_steps']}`, Revived Clusters = `{metrics['n_revived']}`, "
            f"Validation Predict Latency = **`{metrics['val_predict_time_ms']:.2f} ms`**."
        ),
        (
            f"- **Centroid Boundary Tightness:** Mean Distance to Centroid = "
            f"**`{metrics['val_mean_dist_to_centroid']:.4f}`**, "
            f"Mean Relative Margin = **`{metrics['val_mean_margin']:.4f}`**, "
            f"Borderline (`margin < 0.15`) = **`{metrics['val_borderline_lt15_pct']:.2f}%`**."
        ),
        (
            f"- **Split Stability (TV Drift):** Train vs. Validation = "
            f"**`{metrics['tv_drift_train_val']:.4f}`**, "
            f"Train vs. Holdout (10%) = **`{metrics['tv_drift_train_holdout']:.4f}`** "
            "*(0 = identical cluster proportions)*."
        ),
        (
            "- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, "
            "`ReservedRoomType`, `CustomerType`, and `DepositType` were **never** used during "
            "clustering; they are reported strictly post-hoc for business interpretation."
        ),
        "",
        "## Booking Personas",
        "",
    ]

    for r in merged.itertuples():
        lines.extend(
            [
                (
                    f"### Cluster {int(r.Cluster)} — {r.Persona} "
                    f"({r.share_pct:.1f}%, n = {int(r.n_bookings):,})"
                ),
                (
                    f"- **Booking Behavior:** Mean Lead Time `{r.LeadTime_mean:.1f}` days "
                    f"(median `{r.LeadTime_median:.0f}`), `{r.TotalNights_mean:.2f}` nights, "
                    f"Weekend stay `{r.HasWeekend_pct:.0f}%`, Special Requests "
                    f"`{r.HasSpecialReq_pct:.0f}%` (avg `{r.SpecialRequests_mean:.2f}`), "
                    f"Guests `{r.TotalGuests_mean:.2f}`."
                ),
                (
                    f"- **Dominant Categories (post-hoc):** Segment = `{r.Top_MarketSegment}`, "
                    f"Meal = `{r.Top_Meal}`, Room = `{r.Top_ReservedRoomType}`, "
                    f"Customer = `{r.Top_CustomerType}`, Deposit = `{r.Top_DepositType}`."
                ),
                (
                    f"- **E-Means Centroid Geometry:** Mean MSE = `{r.mse_loss_mean:.4f}` "
                    f"(90th pct `{r.sq_loss_p90:.2f}`), Mean Dist = "
                    f"`{r.dist_to_centroid_mean:.4f}`, "
                    f"Borderline (`margin < 0.15`) = `{r.borderline_margin_pct:.1f}%`, "
                    f"Primary Neighbor = `C{int(r.top_runnerup_cluster)} "
                    f"({r.top_runnerup_persona})` "
                    f"(`{r.top_runnerup_share_pct:.1f}%` runner-up share)."
                ),
                (
                    f"- **Post-Hoc Outcomes:** Mean ADR `€{r.ADR_mean_posthoc:.2f}` "
                    f"(median `€{r.ADR_median_posthoc:.2f}`), Est. Stay Revenue "
                    f"`€{r.EstRevenue_mean_posthoc:.2f}`, Cancellation Rate "
                    f"**`{r.CancelRate_pct_posthoc:.1f}%`**."
                ),
                (
                    f"- **Typical Real Booking (Medoid):** LeadTime=`{int(r.medoid_LeadTime)}d`, "
                    f"Nights=`{int(r.medoid_TotalNights)}`, Guests=`{int(r.medoid_TotalGuests)}`, "
                    f"Segment=`{r.medoid_MarketSegment}`, Room=`{r.medoid_RoomType}`, "
                    f"ADR=`€{r.medoid_ADR_posthoc:.2f}`, SqLoss=`{r.medoid_sq_loss:.4f}`."
                ),
                f"- **Recommended Action:** {r.BusinessStrategy}",
                "",
            ]
        )

    lines.extend(["## Centroid Dispersion & Boundary Geometry", ""])
    g_headers = [
        "Cluster",
        "Persona",
        "mse_loss_mean",
        "sq_loss_p90",
        "dist_to_centroid_mean",
        "mean_margin",
        "borderline_lt15_pct",
        "top_runnerup_cluster",
        "top_runnerup_persona",
        "closest_centroid_dist",
    ]
    lines.append("| " + " | ".join(g_headers) + " |")
    lines.append("| " + " | ".join("---" for _ in g_headers) + " |")
    for _, grow in geom_df.iterrows():
        lines.append("| " + " | ".join(str(grow[h]) for h in g_headers) + " |")

    lines.extend(["", "## Train vs. Validation vs. Holdout Stability", ""])
    s_headers = [
        "Cluster",
        "Persona",
        "train_share_pct",
        "val_share_pct",
        "holdout_share_pct",
        "val_minus_train_pct",
        "train_mse_loss",
        "val_mse_loss",
        "val_ADR_posthoc",
        "train_CancelPct_posthoc",
        "val_CancelPct_posthoc",
        "holdout_CancelPct_posthoc",
    ]
    lines.append("| " + " | ".join(s_headers) + " |")
    lines.append("| " + " | ".join("---" for _ in s_headers) + " |")
    for _, srow in stability_df.iterrows():
        lines.append("| " + " | ".join(str(srow[h]) for h in s_headers) + " |")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_emeans_profiling(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    data_path: Path = DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Load saved E-Means artifact without retraining and generate full profiling deliverables."""
    output_dir = Path(output_dir)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    _, (df_train, df_val, df_holdout), fg = load_phase1_data(data_path)
    bundle = _load_emeans_bundle(Path(model_path), df_train, fg)

    # Transform & score strictly with the saved fitted model (zero retraining)
    _, _, train_labels, train_losses, _ = _transform_and_score(bundle, df_train)
    X_val_raw, X_val_model, val_labels, val_losses, val_pred_sec = _transform_and_score(
        bundle, df_val
    )
    _, _, holdout_labels, _, _ = _transform_and_score(bundle, df_holdout)

    d1, second_nearest, margins = _compute_boundary_margins(
        X_val_model, bundle.emeans.cluster_centers_
    )

    # Unsupervised metrics on validation set
    n_active = len(np.unique(val_labels))
    if 2 <= n_active < len(X_val_raw):
        val_sil = float(
            silhouette_score(
                X_val_raw,
                val_labels,
                sample_size=min(5000, len(X_val_raw)),
                random_state=seed,
            )
        )
        val_db = float(davies_bouldin_score(X_val_raw, val_labels))
        val_ch = float(calinski_harabasz_score(X_val_raw, val_labels))
    else:
        val_sil, val_db, val_ch = float("nan"), float("nan"), float("nan")

    profile_df = _build_numeric_profile(df_val, val_labels, val_losses, d1, margins)
    medoid_df = _find_cluster_medoids(
        X_val_model, df_val, val_labels, val_losses, bundle.emeans.cluster_centers_
    )
    cat_long_df, cat_tables = _build_categorical_tables(df_val, val_labels)

    persona_map = dict(zip(profile_df["Cluster"].astype(int), profile_df["Persona"]))
    geom_df, dist_df = _build_centroid_geometry(
        val_labels,
        val_losses,
        d1,
        second_nearest,
        margins,
        bundle.emeans.cluster_centers_,
        persona_map,
    )
    stability_df, tv_val, tv_holdout = _build_stability_table(
        df_train,
        train_labels,
        train_losses,
        df_val,
        val_labels,
        val_losses,
        df_holdout,
        holdout_labels,
        persona_map,
    )

    metrics: dict[str, Any] = {
        "model_file": str(bundle.model_path.name),
        "n_clusters": int(bundle.emeans.n_clusters),
        "batch_size": int(bundle.emeans.batch_size_),
        "decay": round(float(bundle.emeans.decay_), 6),
        "max_epochs": int(bundle.emeans.max_epochs),
        "n_steps": int(bundle.emeans.n_steps_),
        "n_revived": int(bundle.emeans.n_revived_),
        "feature_space": bundle.feature_space,
        "val_n_bookings": int(len(df_val)),
        "val_silhouette": round(val_sil, 4),
        "val_davies_bouldin": round(val_db, 4),
        "val_calinski_harabasz": round(val_ch, 2),
        "train_inertia": round(float(bundle.emeans.inertia_), 2),
        "val_inertia": round(float(val_losses.sum()), 2),
        "val_mean_squared_loss": round(float(val_losses.mean()), 4),
        "train_finalization_loss": round(float(bundle.emeans.finalization_loss_), 4),
        "val_mean_dist_to_centroid": round(float(d1.mean()), 4),
        "val_mean_margin": round(float(margins.mean()), 4),
        "val_borderline_lt15_pct": round(float(100.0 * (margins < 0.15).mean()), 2),
        "val_predict_time_ms": round(val_pred_sec * 1000.0, 2),
        "tv_drift_train_val": round(tv_val, 4),
        "tv_drift_train_holdout": round(tv_holdout, 4),
    }

    # Save CSVs & Markdown summary
    pd.DataFrame([metrics]).to_csv(output_dir / "emeans_validation_metrics.csv", index=False)
    profile_df.to_csv(output_dir / "emeans_numeric_profiles.csv", index=False)
    geom_df.to_csv(output_dir / "emeans_centroid_geometry.csv", index=False)
    dist_df.to_csv(output_dir / "emeans_centroid_distance_matrix.csv")
    medoid_df.to_csv(output_dir / "emeans_cluster_medoids.csv", index=False)
    cat_long_df.to_csv(output_dir / "emeans_categorical_profiles.csv", index=False)
    stability_df.to_csv(output_dir / "emeans_train_vs_val_stability.csv", index=False)
    _write_markdown_summary(
        bundle,
        metrics,
        profile_df,
        medoid_df,
        geom_df,
        stability_df,
        output_dir / "emeans_profile_summary.md",
    )

    # Save 7 profiling figures
    overall_adr = float(df_val["ADR"].mean())
    overall_cancel = float(100.0 * df_val["IsCanceled"].mean())
    overall_mse = float(val_losses.mean())
    cluster_ids = sorted(profile_df["Cluster"].astype(int).tolist())

    _plot_zscore_heatmap(profile_df, fig_dir / "01_feature_heatmap_zscore.png")
    _plot_posthoc_outcomes(
        profile_df, overall_adr, overall_cancel, fig_dir / "02_posthoc_cancel_and_adr.png"
    )
    _plot_numeric_boxplots(
        df_val, val_labels, cluster_ids, fig_dir / "03_numeric_distributions.png"
    )
    _plot_categorical_composition(cat_tables, fig_dir / "04_categorical_composition.png")
    _plot_train_val_stability(
        stability_df, tv_val, tv_holdout, fig_dir / "05_train_vs_val_shares.png"
    )
    _plot_loss_and_centroid_distances(
        geom_df, dist_df, overall_mse, fig_dir / "06_emeans_loss_and_centroid_distances.png"
    )
    _plot_pca_and_convergence(
        X_val_model,
        val_labels,
        bundle.emeans,
        persona_map,
        fig_dir / "07_emeans_2d_pca_and_convergence.png",
    )

    print("=== E-Means Cluster Profiling Complete (No Retraining) ===")
    print("Model loaded:", bundle.model_path)
    print("Model params:", bundle.params)
    print(
        f"Val Silhouette: {metrics['val_silhouette']:.4f} | "
        f"DB: {metrics['val_davies_bouldin']:.4f} | "
        f"CH: {metrics['val_calinski_harabasz']:.2f} | "
        f"Val MSE: {metrics['val_mean_squared_loss']:.4f}"
    )
    print(
        f"Share Stability TV Drift -> Train vs Val: {tv_val:.4f} | "
        f"Train vs Holdout: {tv_holdout:.4f}\n"
    )

    display_cols = [
        "Cluster",
        "Persona",
        "n_bookings",
        "share_pct",
        "LeadTime_mean",
        "TotalNights_mean",
        "HasWeekend_pct",
        "HasSpecialReq_pct",
        "mse_loss_mean",
        "ADR_mean_posthoc",
        "EstRevenue_mean_posthoc",
        "CancelRate_pct_posthoc",
        "Top_MarketSegment",
    ]
    print("--- Numerical & Post-Hoc Profiles (Validation Set) ---")
    print(profile_df[display_cols].to_string(index=False))

    print("\n--- E-Means Centroid Geometry & Neighbor Tightness ---")
    print(
        geom_df[
            [
                "Cluster",
                "Persona",
                "mse_loss_mean",
                "dist_to_centroid_mean",
                "mean_margin",
                "borderline_lt15_pct",
                "top_runnerup_cluster",
                "closest_centroid_dist",
            ]
        ].to_string(index=False)
    )

    print("\n--- Most Representative Real Booking (Medoid) per Cluster ---")
    print(medoid_df.to_string(index=False))

    print("\n--- Train (70%) vs. Validation (20%) vs. Holdout (10%) Stability ---")
    print(
        stability_df[
            [
                "Cluster",
                "Persona",
                "train_share_pct",
                "val_share_pct",
                "holdout_share_pct",
                "val_minus_train_pct",
                "val_mse_loss",
                "val_ADR_posthoc",
                "val_CancelPct_posthoc",
            ]
        ].to_string(index=False)
    )

    print("\nSaved E-Means profiling outputs to:", output_dir.resolve())
    return {
        "metrics": metrics,
        "profile": profile_df,
        "geometry": geom_df,
        "centroid_distances": dist_df,
        "medoids": medoid_df,
        "stability": stability_df,
        "tv_drift_train_val": tv_val,
        "tv_drift_train_holdout": tv_holdout,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_emeans_profiling(
        model_path=args.model,
        data_path=args.data,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
