"""Standalone 2D PCA HDBSCAN Clustering training & profiling script.

Fits a leakage-free Pipeline (Trial A preprocessor -> PCA(2) -> sklearn HDBSCAN leaf)
strictly on the 70% training split, saves the fitted 2D model artifact, and generates
full cluster profiles, noise (-1) vs. clustered profile, medoids, categorical breakdowns,
train-vs-validation stability, and 6 profiling figures under outputs/hdbscan_profiling_2d/.

Intentionally does NOT modify any existing model, preprocessing, or profiling files.

Usage:
    python src/hotel_booking/clustering/profile_hdbscan_2d.py
"""

import argparse
import time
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
from hotel_booking.clustering.model.hdbscan_optuna import HDBSCANCentroidModel
from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    build_preprocessor,
    load_phase1_data,
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "hdbscan_profiling_2d"
CATEGORICAL_PROFILE_COLS = [
    "MarketSegment",
    "Meal",
    "ReservedRoomType",
    "CustomerType",
    "DistributionChannel",
]


def _assign_persona(row: pd.Series) -> tuple[str, str]:
    """Derive a concise business persona name & strategy note from cluster characteristics."""
    lead = float(row["LeadTime_mean"])
    nights = float(row["TotalNights_mean"])
    wknd = float(row["HasWeekend_pct"])
    req = float(row["HasSpecialReq_pct"])

    if lead < 25:
        if wknd >= 50:
            return (
                "Last-Minute Weekend Stays",
                "Short notice, low cancel risk; focus on mobile check-in and weekend add-ons.",
            )
        return (
            "Last-Minute Short Stays",
            "Urgent/short-notice bookings with low cancellation risk; preserve direct flexible rates.",
        )

    stay_label = (
        "Long Weekend"
        if (wknd >= 65 and nights >= 3.5)
        else ("Weekend" if wknd >= 65 else ("Weekday" if wknd <= 35 else "Mixed-Week"))
    )
    if req >= 65:
        return (
            f"Engaged Advance {stay_label}",
            "High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty offers.",
        )
    if req <= 35:
        return (
            f"High-Risk Advance {stay_label}",
            "Booked far ahead with few/no requests and elevated cancel rate; use deposits & pre-arrival reminders.",
        )
    return (
        f"Mid-Range Advance {stay_label}",
        "Balanced mid-engagement advance bookings; encourage pre-stay personalization to reduce cancellations.",
    )


def _find_cluster_medoids(
    X_2d: np.ndarray,
    df_eval: pd.DataFrame,
    labels: np.ndarray,
    centers_2d: np.ndarray,
    cluster_ids: np.ndarray,
) -> pd.DataFrame:
    """Find the single real booking closest to each HDBSCAN centroid in 2D PCA space."""
    rows: list[dict[str, Any]] = []
    df_reset = df_eval.reset_index(drop=True)
    for pos, cid in enumerate(cluster_ids):
        idx = np.where(labels == cid)[0]
        if len(idx) == 0:
            continue
        dists = cdist(X_2d[idx], centers_2d[pos : pos + 1], metric="euclidean").ravel()
        best_i = int(idx[int(np.argmin(dists))])
        rec = df_reset.iloc[best_i]
        rows.append(
            {
                "Cluster": int(cid),
                "medoid_val_index": best_i,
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


def _build_numeric_profile(df_eval: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Compute comprehensive numerical & post-hoc business metrics per cluster."""
    d = df_eval.copy().reset_index(drop=True)
    d["Cluster"] = labels
    d["EstimatedRevenue"] = d["ADR"] * d["TotalNights"]

    agg = d.groupby("Cluster").agg(
        n_bookings=("Cluster", "size"),
        LeadTime_mean=("LeadTime", "mean"),
        LeadTime_median=("LeadTime", "median"),
        TotalNights_mean=("TotalNights", "mean"),
        TotalNights_median=("TotalNights", "median"),
        WeekendNights_mean=("StaysInWeekendNights", "mean"),
        WeekNights_mean=("StaysInWeekNights", "mean"),
        HasWeekend_pct=("HasWeekend", lambda s: 100.0 * s.mean()),
        HasSpecialReq_pct=("HasSpecialReq", lambda s: 100.0 * s.mean()),
        SpecialRequests_mean=("TotalOfSpecialRequests", "mean"),
        TotalGuests_mean=("TotalGuests", "mean"),
        HasChildren_pct=("Children", lambda s: 100.0 * (s.fillna(0) > 0).mean()),
        RepeatedGuest_pct=("IsRepeatedGuest", lambda s: 100.0 * s.mean()),
        PrevCancel_pct=("HasPreviousCancellation", lambda s: 100.0 * s.mean()),
        ParkingReq_pct=("RequiredCarParkingSpaces", lambda s: 100.0 * (s > 0).mean()),
        ADR_mean_posthoc=("ADR", "mean"),
        ADR_median_posthoc=("ADR", "median"),
        EstRevenue_mean_posthoc=("EstimatedRevenue", "mean"),
        CancelRate_pct_posthoc=("IsCanceled", lambda s: 100.0 * s.mean()),
    )
    agg.insert(1, "share_pct", 100.0 * agg["n_bookings"] / len(d))

    for col in ("MarketSegment", "Meal", "ReservedRoomType", "CustomerType"):
        if col in d.columns:
            top_cat = d.groupby("Cluster")[col].agg(
                lambda s: (
                    f"{s.value_counts().index[0]} ({100.0 * s.value_counts(normalize=True).iloc[0]:.0f}%)"
                )
            )
            agg[f"Top_{col}"] = top_cat

    agg = agg.reset_index()
    personas, strategies = [], []
    for _, row in agg.iterrows():
        p_name, strat = _assign_persona(row)
        personas.append(p_name)
        strategies.append(strat)
    agg.insert(1, "Persona", personas)
    agg["BusinessStrategy"] = strategies

    for col in agg.columns:
        if pd.api.types.is_float_dtype(agg[col]):
            agg[col] = agg[col].round(2)
    return agg


def _build_noise_profile(df_train: pd.DataFrame, hdb_step: HDBSCANCentroidModel) -> pd.DataFrame:
    """Profile HDBSCAN training-sample noise (-1) vs. core clustered bookings in 2D PCA."""
    sample_df = df_train.iloc[hdb_step.sample_indices_].copy().reset_index(drop=True)
    sample_df["Group"] = np.where(hdb_step.sample_labels_ == -1, "Noise (-1)", "Clustered (>=0)")
    prof = sample_df.groupby("Group").agg(
        n_bookings=("Group", "size"),
        LeadTime_mean=("LeadTime", "mean"),
        TotalNights_mean=("TotalNights", "mean"),
        HasWeekend_pct=("HasWeekend", lambda s: 100.0 * s.mean()),
        HasSpecialReq_pct=("HasSpecialReq", lambda s: 100.0 * s.mean()),
        TotalGuests_mean=("TotalGuests", "mean"),
        ADR_mean_posthoc=("ADR", "mean"),
        CancelRate_pct_posthoc=("IsCanceled", lambda s: 100.0 * s.mean()),
    )
    prof.insert(1, "share_pct", 100.0 * prof["n_bookings"] / len(sample_df))
    prof = prof.reset_index()
    for col in prof.columns:
        if pd.api.types.is_float_dtype(prof[col]):
            prof[col] = prof[col].round(2)
    return prof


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
    df_val: pd.DataFrame,
    val_labels: np.ndarray,
    persona_map: dict[int, str],
) -> tuple[pd.DataFrame, float]:
    """Compare cluster shares and key metrics between training (70%) and validation (20%)."""
    all_ids = sorted(set(np.unique(train_labels)).union(set(np.unique(val_labels))))
    rows: list[dict[str, Any]] = []
    tr_shares, va_shares = [], []

    for cid in all_ids:
        tr_m = train_labels == cid
        va_m = val_labels == cid
        tr_s = float(100.0 * tr_m.mean())
        va_s = float(100.0 * va_m.mean())
        tr_shares.append(tr_s / 100.0)
        va_shares.append(va_s / 100.0)
        rows.append(
            {
                "Cluster": int(cid),
                "Persona": persona_map.get(int(cid), f"Cluster {cid}"),
                "train_share_pct": round(tr_s, 2),
                "val_share_pct": round(va_s, 2),
                "share_diff_pct": round(va_s - tr_s, 2),
                "train_LeadTime": round(float(df_train.loc[tr_m, "LeadTime"].mean()), 2),
                "val_LeadTime": round(float(df_val.loc[va_m, "LeadTime"].mean()), 2),
                "train_ADR_posthoc": round(float(df_train.loc[tr_m, "ADR"].mean()), 2),
                "val_ADR_posthoc": round(float(df_val.loc[va_m, "ADR"].mean()), 2),
                "train_CancelPct_posthoc": round(
                    float(100.0 * df_train.loc[tr_m, "IsCanceled"].mean()), 2
                ),
                "val_CancelPct_posthoc": round(
                    float(100.0 * df_val.loc[va_m, "IsCanceled"].mean()), 2
                ),
            }
        )

    tv_drift = float(0.5 * np.abs(np.array(va_shares) - np.array(tr_shares)).sum())
    return pd.DataFrame(rows), tv_drift


def _plot_2d_clusters(
    X_val_2d: np.ndarray,
    labels: np.ndarray,
    centers_2d: np.ndarray,
    ev_ratio: np.ndarray,
    k: int,
    val_sil: float,
    noise_pct: float,
    out_path: Path,
) -> None:
    """Plot the native 2D PCA cluster space and HDBSCAN training centroids."""
    plt.figure(figsize=(8.8, 6.2))
    sc = plt.scatter(X_val_2d[:, 0], X_val_2d[:, 1], c=labels, cmap="tab10", s=10, alpha=0.55)
    plt.scatter(
        centers_2d[:, 0],
        centers_2d[:, 1],
        c="black",
        marker="X",
        s=160,
        edgecolor="white",
        linewidth=1.3,
        label="Training Centroids",
    )
    plt.xlabel(f"PC1 ({ev_ratio[0] * 100:.1f}% variance)")
    plt.ylabel(f"PC2 ({ev_ratio[1] * 100:.1f}% variance)")
    plt.title(
        f"2D PCA HDBSCAN Clusters (leaf, k={k}, Val Sil={val_sil:.4f}, "
        f"Train Noise={noise_pct:.1f}%, Var={ev_ratio.sum() * 100:.1f}%)"
    )
    plt.colorbar(sc, label="Cluster")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()


def _plot_zscore_heatmap(profile_df: pd.DataFrame, out_path: Path) -> None:
    """Plot standardized (z-score) cluster profile heatmap across behavioral + post-hoc metrics."""
    cols = [
        ("LeadTime_mean", "Lead Time"),
        ("TotalNights_mean", "Total Nights"),
        ("HasWeekend_pct", "Weekend %"),
        ("HasSpecialReq_pct", "Special Req %"),
        ("TotalGuests_mean", "Total Guests"),
        ("HasChildren_pct", "Children %"),
        ("ADR_mean_posthoc", "ADR (post-hoc)"),
        ("EstRevenue_mean_posthoc", "Est. Rev (post-hoc)"),
        ("CancelRate_pct_posthoc", "Cancel % (post-hoc)"),
    ]
    mat = profile_df[[c for c, _ in cols]].to_numpy(dtype=float)
    z = (mat - mat.mean(axis=0)) / np.where(mat.std(axis=0) > 0, mat.std(axis=0), 1.0)

    row_labels = [
        f"C{int(r.Cluster)}: {r.Persona} ({r.share_pct:.1f}%)" for r in profile_df.itertuples()
    ]
    col_labels = [lbl for _, lbl in cols]

    fig, ax = plt.subplots(figsize=(12, 4.8))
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
                j, i, txt, ha="center", va="center", color=color, fontsize=8.5, fontweight="bold"
            )

    ax.set_title("2D PCA HDBSCAN Cluster Profile Heatmap (Colors = Z-Score, Numbers = Means)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Z-score relative to cluster average")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_posthoc_outcomes(
    profile_df: pd.DataFrame, overall_adr: float, overall_cancel: float, out_path: Path
) -> None:
    """Side-by-side post-hoc Cancellation Rate and Mean ADR per cluster."""
    labels = [f"C{int(r.Cluster)}\n{r.Persona}" for r in profile_df.itertuples()]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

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
            fontsize=8.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Cancellation Rate (%)")
    ax.set_title("2D PCA HDBSCAN — Post-Hoc Cancellation Rate")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    adrs = profile_df["ADR_mean_posthoc"].to_numpy()
    bars = ax.bar(x, adrs, color="mediumpurple", edgecolor="black", alpha=0.88)
    ax.axhline(
        overall_adr, ls="--", color="crimson", lw=1.5, label=f"Overall Avg (€{overall_adr:.1f})"
    )
    for b, v in zip(bars, adrs):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.2,
            f"€{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Mean ADR (€)")
    ax.set_title("2D PCA HDBSCAN — Post-Hoc Mean ADR")
    ax.set_ylim(0, max(adrs) * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_numeric_boxplots(
    df_val: pd.DataFrame, labels: np.ndarray, cluster_ids: list[int], out_path: Path
) -> None:
    """Boxplots of LeadTime, TotalNights, and post-hoc ADR across 2D clusters."""
    d = df_val.copy().reset_index(drop=True)
    d["Cluster"] = labels

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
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

    fig.suptitle("2D PCA HDBSCAN Cluster Distributions (Validation Set, fliers hidden)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_categorical_composition(cat_tables: dict[str, pd.DataFrame], out_path: Path) -> None:
    """Stacked 100% bar charts for MarketSegment, Meal, ReservedRoomType, CustomerType."""
    plot_cols = [
        c for c in ("MarketSegment", "Meal", "ReservedRoomType", "CustomerType") if c in cat_tables
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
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
        ax.set_title(f"{col} Breakdown by 2D HDBSCAN Cluster (%)")
        ax.set_ylabel("Share (%)")
        ax.set_xlabel("Cluster")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_train_val_stability(stability_df: pd.DataFrame, tv_drift: float, out_path: Path) -> None:
    """Grouped bar chart comparing Training vs. Validation cluster shares."""
    x = np.arange(len(stability_df))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(
        x - w / 2,
        stability_df["train_share_pct"],
        width=w,
        label="Train (70%)",
        color="steelblue",
        edgecolor="black",
    )
    ax.bar(
        x + w / 2,
        stability_df["val_share_pct"],
        width=w,
        label="Validation (20%)",
        color="mediumpurple",
        edgecolor="black",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"C{int(r.Cluster)}\n{r.Persona}" for r in stability_df.itertuples()],
        rotation=20,
        ha="right",
        fontsize=8.5,
    )
    ax.set_ylabel("Cluster Share (%)")
    ax.set_title(
        f"2D PCA HDBSCAN Share Stability: Train vs. Validation (TV Drift = {tv_drift:.4f})"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _md_table(df: pd.DataFrame) -> list[str]:
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return lines


def _write_markdown_summary(
    metrics: dict[str, Any],
    profile_df: pd.DataFrame,
    medoid_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write a clean Markdown persona report for the 2D PCA HDBSCAN model."""
    merged = profile_df.merge(medoid_df, on="Cluster", how="left")
    lines = [
        "# 2D PCA HDBSCAN Clustering — Cluster Profile Report",
        "",
        f"- **Model:** `sklearn.cluster.HDBSCAN` (`leaf`, `min_cluster_size={metrics['min_cluster_size']}`, `min_samples={metrics['min_samples']}`, `sample_size={metrics['sample_size']}`) trained in **2D PCA** space.",
        f"- **PCA Explained Variance (fit on train only):** `{metrics['pca_total_var_pct']:.2f}%` (`PC1={metrics['pc1_var_pct']:.2f}%`, `PC2={metrics['pc2_var_pct']:.2f}%`).",
        f"- **Validation Metrics (2D PCA, n={int(profile_df['n_bookings'].sum()):,}):** `k={metrics['n_clusters']}`, Silhouette = **`{metrics['val_silhouette']:.4f}`**, Davies-Bouldin = **`{metrics['val_davies_bouldin']:.4f}`**, Calinski-Harabasz = **`{metrics['val_calinski_harabasz']:.2f}`**.",
        f"- **Training Sample Noise (-1):** `{metrics['sample_noise_pct']:.2f}%` | **Train vs. Validation TV Drift:** `{metrics['tv_drift']:.4f}`.",
        "- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, and `ReservedRoomType` were **never** used in training; shown strictly post-hoc.",
        "",
        "## Booking Personas (2D PCA Space)",
        "",
    ]
    for r in merged.itertuples():
        lines.extend(
            [
                f"### Cluster {int(r.Cluster)} — {r.Persona} ({r.share_pct:.1f}%, n = {int(r.n_bookings):,})",
                f"- **Booking Behavior:** Mean Lead Time `{r.LeadTime_mean:.1f}` days (median `{r.LeadTime_median:.0f}`), `{r.TotalNights_mean:.2f}` nights, Weekend stay `{r.HasWeekend_pct:.0f}%`, Special Requests `{r.HasSpecialReq_pct:.0f}%` (avg `{r.SpecialRequests_mean:.2f}`), Guests `{r.TotalGuests_mean:.2f}`.",
                f"- **Dominant Categories:** Segment = `{r.Top_MarketSegment}`, Meal = `{r.Top_Meal}`, Room = `{r.Top_ReservedRoomType}`, Customer = `{r.Top_CustomerType}`.",
                f"- **Post-Hoc Outcomes:** Mean ADR `€{r.ADR_mean_posthoc:.2f}` (median `€{r.ADR_median_posthoc:.2f}`), Est. Stay Revenue `€{r.EstRevenue_mean_posthoc:.2f}`, Cancellation Rate **`{r.CancelRate_pct_posthoc:.1f}%`**.",
                f"- **Typical Real Booking (Medoid):** LeadTime=`{int(r.medoid_LeadTime)}d`, Nights=`{int(r.medoid_TotalNights)}`, Guests=`{int(r.medoid_TotalGuests)}`, Segment=`{r.medoid_MarketSegment}`, Room=`{r.medoid_RoomType}`, ADR=`€{r.medoid_ADR_posthoc:.2f}`.",
                f"- **Recommended Action:** {r.BusinessStrategy}",
                "",
            ]
        )

    lines.extend(
        ["## Training Sample: Noise (-1) vs. Clustered Bookings", "", *_md_table(noise_df), ""]
    )
    lines.extend(["## Train vs. Validation Share Stability", "", *_md_table(stability_df), ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_hdbscan_2d_profiling(
    *,
    min_cluster_size_frac: float = 0.10,
    min_samples: int = 30,
    cluster_selection_method: str = "leaf",
    sample_size: int = 5000,
    data_path: Path = DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fit 2D PCA HDBSCAN pipeline on df_train and profile on df_val."""
    output_dir = Path(output_dir)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    _, (df_train, df_val, _), fg = load_phase1_data(data_path)
    features = fg.all_features

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(fg)),
            ("pca", PCA(n_components=2, random_state=seed)),
            (
                "hdbscan",
                HDBSCANCentroidModel(
                    min_cluster_size_frac=min_cluster_size_frac,
                    min_samples=min_samples,
                    cluster_selection_method=cluster_selection_method,
                    metric="euclidean",
                    alpha=1.0,
                    sample_size=sample_size,
                    random_state=seed,
                ),
            ),
        ]
    )

    t0 = time.perf_counter()
    pipe.fit(df_train[features])
    fit_sec = time.perf_counter() - t0

    # Persist fitted 2D pipeline & verify retraining-free reload
    model_path = output_dir / "hdbscan_2d_model.pkl"
    joblib.dump(
        {
            "pipeline": pipe,
            "feature_names": features,
            "params": {
                "min_cluster_size_frac": min_cluster_size_frac,
                "min_samples": min_samples,
                "cluster_selection_method": cluster_selection_method,
                "sample_size": sample_size,
            },
        },
        model_path,
    )

    train_labels = pipe.predict(df_train[features])
    val_labels = pipe.predict(df_val[features])
    assert np.array_equal(joblib.load(model_path)["pipeline"].predict(df_val[features]), val_labels)

    X_val_4d = as_dense_float(pipe.named_steps["preprocessor"].transform(df_val[features]))
    pca_step: PCA = pipe.named_steps["pca"]
    X_val_2d = pca_step.transform(X_val_4d)
    hdb_step: HDBSCANCentroidModel = pipe.named_steps["hdbscan"]

    val_sil_2d = float(
        silhouette_score(
            X_val_2d, val_labels, sample_size=min(3000, len(X_val_2d)), random_state=seed
        )
    )
    val_db_2d = float(davies_bouldin_score(X_val_2d, val_labels))
    val_ch_2d = float(calinski_harabasz_score(X_val_2d, val_labels))
    val_sil_4d_ref = float(
        silhouette_score(
            X_val_4d, val_labels, sample_size=min(3000, len(X_val_4d)), random_state=seed
        )
    )

    profile_df = _build_numeric_profile(df_val, val_labels)
    medoid_df = _find_cluster_medoids(
        X_val_2d, df_val, val_labels, hdb_step.cluster_centers_, hdb_step.cluster_ids_
    )
    noise_df = _build_noise_profile(df_train, hdb_step)
    cat_long_df, cat_tables = _build_categorical_tables(df_val, val_labels)

    persona_map = dict(zip(profile_df["Cluster"].astype(int), profile_df["Persona"]))
    stability_df, tv_drift = _build_stability_table(
        df_train, train_labels, df_val, val_labels, persona_map
    )

    ev = pca_step.explained_variance_ratio_
    metrics = {
        "space": "2D_PCA",
        "n_clusters": int(hdb_step.n_clusters_),
        "min_cluster_size": int(hdb_step.effective_min_cluster_size_),
        "min_samples": int(hdb_step.effective_min_samples_),
        "cluster_selection_method": cluster_selection_method,
        "sample_size": int(sample_size),
        "sample_noise_pct": round(float(hdb_step.sample_noise_pct_), 2),
        "pc1_var_pct": round(float(ev[0] * 100.0), 2),
        "pc2_var_pct": round(float(ev[1] * 100.0), 2),
        "pca_total_var_pct": round(float(ev.sum() * 100.0), 2),
        "sample_silhouette": round(float(hdb_step.sample_silhouette_), 4),
        "val_silhouette": round(val_sil_2d, 4),
        "val_davies_bouldin": round(val_db_2d, 4),
        "val_calinski_harabasz": round(val_ch_2d, 2),
        "val_silhouette_in_4d_ref": round(val_sil_4d_ref, 4),
        "tv_drift": round(tv_drift, 4),
        "fit_time_sec": round(fit_sec, 4),
    }

    # Save tables & summary
    pd.DataFrame([metrics]).to_csv(output_dir / "hdbscan_2d_metrics.csv", index=False)
    profile_df.to_csv(output_dir / "hdbscan_2d_numeric_profiles.csv", index=False)
    medoid_df.to_csv(output_dir / "hdbscan_2d_cluster_medoids.csv", index=False)
    noise_df.to_csv(output_dir / "hdbscan_2d_noise_profile.csv", index=False)
    cat_long_df.to_csv(output_dir / "hdbscan_2d_categorical_profiles.csv", index=False)
    stability_df.to_csv(output_dir / "hdbscan_2d_train_vs_val_stability.csv", index=False)
    _write_markdown_summary(
        metrics,
        profile_df,
        medoid_df,
        noise_df,
        stability_df,
        output_dir / "hdbscan_2d_profile_summary.md",
    )

    # Save figures
    overall_adr = float(df_val["ADR"].mean())
    overall_cancel = float(100.0 * df_val["IsCanceled"].mean())
    cluster_ids = sorted(profile_df["Cluster"].astype(int).tolist())

    _plot_2d_clusters(
        X_val_2d,
        val_labels,
        hdb_step.cluster_centers_,
        ev,
        int(hdb_step.n_clusters_),
        val_sil_2d,
        float(hdb_step.sample_noise_pct_),
        fig_dir / "00_2d_pca_clusters.png",
    )
    _plot_zscore_heatmap(profile_df, fig_dir / "01_feature_heatmap_zscore.png")
    _plot_posthoc_outcomes(
        profile_df, overall_adr, overall_cancel, fig_dir / "02_posthoc_cancel_and_adr.png"
    )
    _plot_numeric_boxplots(
        df_val, val_labels, cluster_ids, fig_dir / "03_numeric_distributions.png"
    )
    _plot_categorical_composition(cat_tables, fig_dir / "04_categorical_composition.png")
    _plot_train_val_stability(stability_df, tv_drift, fig_dir / "05_train_vs_val_shares.png")

    print("=== 2D PCA HDBSCAN Clustering & Profiling Complete ===")
    print(pd.DataFrame([metrics]).to_string(index=False))

    display_cols = [
        "Cluster",
        "Persona",
        "n_bookings",
        "share_pct",
        "LeadTime_mean",
        "TotalNights_mean",
        "HasWeekend_pct",
        "HasSpecialReq_pct",
        "TotalGuests_mean",
        "ADR_mean_posthoc",
        "EstRevenue_mean_posthoc",
        "CancelRate_pct_posthoc",
        "Top_MarketSegment",
    ]
    print("\n--- Numerical & Post-Hoc Profiles (2D PCA, Validation Set) ---")
    print(profile_df[display_cols].to_string(index=False))

    print("\n--- Training Sample Noise (-1) vs. Clustered Bookings ---")
    print(noise_df.to_string(index=False))

    print("\n--- Most Representative Real Booking (Medoid) per Cluster ---")
    print(medoid_df.to_string(index=False))

    print("\n--- Train (70%) vs. Validation (20%) Stability ---")
    print(stability_df.to_string(index=False))

    print("\nSaved 2D HDBSCAN profiling outputs to:", output_dir.resolve())
    return {"metrics": metrics, "profile": profile_df, "noise": noise_df, "stability": stability_df}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcs-frac", type=float, default=0.10)
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument("--method", choices=("eom", "leaf"), default="leaf")
    parser.add_argument("--sample", type=int, default=5000)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_hdbscan_2d_profiling(
        min_cluster_size_frac=args.mcs_frac,
        min_samples=args.min_samples,
        cluster_selection_method=args.method,
        sample_size=args.sample,
        data_path=args.data,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
