"""Standalone cluster profiling & interpretation script for Optuna-Tuned K-Means (4D).

Loads the saved Optuna-tuned K-Means pipeline without retraining and generates:
  - Detailed numerical & post-hoc business profiles (mean/median, revenue, cancel risk, medoids)
  - Categorical composition breakdowns (MarketSegment, Meal, ReservedRoomType, CustomerType, etc.)
  - Train vs. Validation stability comparison (Total Variation share drift)
  - 5 publication-ready profiling charts (z-score heatmap, post-hoc ADR/cancel bars, distributions,
    stacked categorical composition, and train-vs-val share stability)
  - Plain-English persona summary report (kmeans_profile_summary.md)

Intentionally does NOT modify any existing model, preprocessing, or profiling files.

Usage:
    python src/hotel_booking/clustering/profile_kmeans.py
"""

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, SEED
from hotel_booking.clustering.preprocessing.data_loader import as_dense_float, load_phase1_data

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "outputs" / "kmeans_optuna" / "kmeans_optuna_model.pkl"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "kmeans_profiling"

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
                "Last-Minute Weekend Getaways",
                "Short notice, low cancel risk; target with weekend upsells & mobile express check-in.",
            )
        return (
            "Last-Minute Short Weekday",
            "Likely urgent business/transit stays; lowest cancellation risk, keep flexible direct rates.",
        )

    stay_label = (
        "Long Weekend"
        if (wknd >= 50 and nights >= 3.5)
        else ("Weekend" if wknd >= 50 else "Weekday")
    )
    if req >= 50:
        return (
            f"Engaged Advance {stay_label}",
            "High ADR & moderate-low cancel risk; prioritize special-request fulfillment & loyalty perks.",
        )
    return (
        f"High-Risk Advance {stay_label}",
        "Booked far ahead with zero special requests (~46% cancel rate); apply deposits, reminders & overbooking buffers.",
    )


def _find_cluster_medoids(
    X_proc: np.ndarray,
    df_eval: pd.DataFrame,
    labels: np.ndarray,
    centers: np.ndarray,
) -> pd.DataFrame:
    """Find the single real booking closest to each K-Means centroid in standardized 4D space."""
    rows: list[dict[str, Any]] = []
    df_reset = df_eval.reset_index(drop=True)
    for cid in range(len(centers)):
        idx = np.where(labels == cid)[0]
        if len(idx) == 0:
            continue
        dists = cdist(X_proc[idx], centers[cid : cid + 1], metric="euclidean").ravel()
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

    fig, ax = plt.subplots(figsize=(12, 5.5))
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

    ax.set_title("K-Means (4D) Cluster Profile Heatmap (Colors = Z-Score, Numbers = Actual Means)")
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
    ax.set_title("K-Means (4D) — Post-Hoc Cancellation Rate by Cluster")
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
            v + 1.2,
            f"€{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Mean ADR (€)")
    ax.set_title("K-Means (4D) — Post-Hoc Mean ADR by Cluster")
    ax.set_ylim(0, max(adrs) * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_numeric_boxplots(
    df_val: pd.DataFrame, labels: np.ndarray, cluster_ids: list[int], out_path: Path
) -> None:
    """Boxplots of LeadTime, TotalNights, and post-hoc ADR across clusters."""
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

    fig.suptitle(
        "K-Means (4D) Cluster Feature Distributions (Validation Set, fliers hidden)", y=1.02
    )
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
        ax.set_title(f"{col} Breakdown by K-Means Cluster (%)")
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
        color="darkorange",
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
        f"K-Means (4D) Cluster Share Stability: Train vs. Validation (TV Drift = {tv_drift:.4f})"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_summary(
    metrics: dict[str, Any],
    profile_df: pd.DataFrame,
    medoid_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    best_params: dict[str, Any],
    out_path: Path,
) -> None:
    """Write a clean Markdown persona report for Optuna-Tuned K-Means."""
    merged = profile_df.merge(medoid_df, on="Cluster", how="left")
    lines = [
        "# Optuna-Tuned K-Means (4D) — Cluster Profile Report",
        "",
        f"- **Model:** `KMeans` (`{best_params}`)",
        f"- **Validation Metrics (4D, n={int(profile_df['n_bookings'].sum()):,}):** Silhouette = **`{metrics['val_silhouette']:.4f}`**, Davies-Bouldin = **`{metrics['val_davies_bouldin']:.4f}`**, Calinski-Harabasz = **`{metrics['val_calinski_harabasz']:.2f}`**.",
        f"- **Train vs. Validation Share Stability (TV Drift):** `{metrics['tv_drift']:.4f}` *(0 = identical proportions)*",
        "- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, and `ReservedRoomType` were **never** used during clustering; shown strictly post-hoc.",
        "",
        "## Booking Personas",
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

    lines.append("## Train vs. Validation Share Stability")
    lines.append("")
    headers = list(stability_df.columns)
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, srow in stability_df.iterrows():
        lines.append("| " + " | ".join(str(srow[h]) for h in headers) + " |")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_kmeans_profiling(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    data_path: Path = DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Load saved Optuna-tuned K-Means pipeline and produce full cluster profiles & visuals."""
    output_dir = Path(output_dir)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    saved = joblib.load(model_path)
    pipeline = saved["pipeline"]
    feature_names: list[str] = saved["feature_names"]
    best_params: dict[str, Any] = saved["best_params"]

    _, (df_train, df_val, _), _ = load_phase1_data(data_path)

    # Predict without retraining!
    train_labels = pipeline.predict(df_train[feature_names])
    val_labels = pipeline.predict(df_val[feature_names])
    X_val_proc = as_dense_float(
        pipeline.named_steps["preprocessor"].transform(df_val[feature_names])
    )
    km_step = pipeline.named_steps["kmeans"]

    val_sil = float(
        silhouette_score(
            X_val_proc, val_labels, sample_size=min(3000, len(X_val_proc)), random_state=SEED
        )
    )
    val_db = float(davies_bouldin_score(X_val_proc, val_labels))
    val_ch = float(calinski_harabasz_score(X_val_proc, val_labels))

    profile_df = _build_numeric_profile(df_val, val_labels)
    medoid_df = _find_cluster_medoids(X_val_proc, df_val, val_labels, km_step.cluster_centers_)
    cat_long_df, cat_tables = _build_categorical_tables(df_val, val_labels)

    persona_map = dict(zip(profile_df["Cluster"].astype(int), profile_df["Persona"]))
    stability_df, tv_drift = _build_stability_table(
        df_train, train_labels, df_val, val_labels, persona_map
    )

    metrics = {
        "space": "4D_Trial_A",
        "n_clusters": int(best_params["n_clusters"]),
        "val_silhouette": round(val_sil, 4),
        "val_davies_bouldin": round(val_db, 4),
        "val_calinski_harabasz": round(val_ch, 2),
        "tv_drift": round(tv_drift, 4),
    }

    # Save tables & report
    pd.DataFrame([metrics]).to_csv(output_dir / "kmeans_metrics.csv", index=False)
    profile_df.to_csv(output_dir / "kmeans_numeric_profiles.csv", index=False)
    medoid_df.to_csv(output_dir / "kmeans_cluster_medoids.csv", index=False)
    cat_long_df.to_csv(output_dir / "kmeans_categorical_profiles.csv", index=False)
    stability_df.to_csv(output_dir / "kmeans_train_vs_val_stability.csv", index=False)
    _write_markdown_summary(
        metrics,
        profile_df,
        medoid_df,
        stability_df,
        best_params,
        output_dir / "kmeans_profile_summary.md",
    )

    # Save figures
    overall_adr = float(df_val["ADR"].mean())
    overall_cancel = float(100.0 * df_val["IsCanceled"].mean())
    cluster_ids = sorted(profile_df["Cluster"].astype(int).tolist())

    _plot_zscore_heatmap(profile_df, fig_dir / "01_feature_heatmap_zscore.png")
    _plot_posthoc_outcomes(
        profile_df, overall_adr, overall_cancel, fig_dir / "02_posthoc_cancel_and_adr.png"
    )
    _plot_numeric_boxplots(
        df_val, val_labels, cluster_ids, fig_dir / "03_numeric_distributions.png"
    )
    _plot_categorical_composition(cat_tables, fig_dir / "04_categorical_composition.png")
    _plot_train_val_stability(stability_df, tv_drift, fig_dir / "05_train_vs_val_shares.png")

    print("=== Optuna-Tuned K-Means (4D) Profiling Complete (No Retraining) ===")
    print("Model loaded:", model_path)
    print("Best params: ", best_params)
    print(
        f"Val Sil: {val_sil:.4f} | Val DB: {val_db:.4f} | Val CH: {val_ch:.2f} | "
        f"Train vs. Val TV Drift: {tv_drift:.4f}\n"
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
        "TotalGuests_mean",
        "ADR_mean_posthoc",
        "EstRevenue_mean_posthoc",
        "CancelRate_pct_posthoc",
        "Top_MarketSegment",
    ]
    print("--- Numerical & Post-Hoc Profiles (Validation Set) ---")
    print(profile_df[display_cols].to_string(index=False))

    print("\n--- Most Representative Real Booking (Medoid) per Cluster ---")
    print(medoid_df.to_string(index=False))

    print("\n--- Train (70%) vs. Validation (20%) Stability ---")
    print(stability_df.to_string(index=False))

    print("\nSaved K-Means profiling outputs to:", output_dir.resolve())
    return {
        "metrics": metrics,
        "profile": profile_df,
        "medoids": medoid_df,
        "stability": stability_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_kmeans_profiling(model_path=args.model, data_path=args.data, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
