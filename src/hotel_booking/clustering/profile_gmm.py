"""Standalone cluster profiling & interpretation script for Gaussian Mixture Model (GMM).

Loads a saved fitted GMM artifact (default: Optuna-Tuned GMM at
`outputs/gmm_optuna/gmm_optuna_model.pkl`) without retraining and generates:
  - Unsupervised & probabilistic validation metrics (Silhouette, DB, CH, BIC, AIC, LL,
    posterior confidence, entropy, borderline share, and train/val/holdout TV drift)
  - Detailed numerical & post-hoc business profiles (mean/median, revenue, cancel risk,
    GMM mixture weights, posterior confidence, and representative real bookings/medoids)
  - Probabilistic uncertainty & soft-boundary overlap analysis across Gaussian components
  - Categorical composition breakdowns (MarketSegment, Meal, ReservedRoomType,
    CustomerType, DistributionChannel, DepositType)
  - Train (70%) vs. Validation (20%) vs. Holdout (10%) share & outcome stability comparison
  - 7 publication-ready profiling figures (z-score heatmap, post-hoc ADR/cancel bars,
    numeric distributions, stacked categorical composition, split share stability,
    GMM posterior confidence & overlap matrix, and 2D PCA covariance ellipses)
  - Plain-English Markdown persona & strategy report (`gmm_profile_summary.md`)

Intentionally does NOT modify any original model, preprocessing, or runner files.

Usage:
    python src/hotel_booking/clustering/profile_gmm.py
    python src/hotel_booking/clustering/profile_gmm.py --model <path-to-gmm-pkl>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, SEED, USE_ADR
from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    engineer_features,
    load_phase1_data,
)

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "outputs" / "gmm_optuna" / "gmm_optuna_model.pkl"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "gmm_profiling"

CATEGORICAL_PROFILE_COLS = [
    "MarketSegment",
    "Meal",
    "ReservedRoomType",
    "CustomerType",
    "DistributionChannel",
    "DepositType",
]


@dataclass
class LoadedGMMBundle:
    """Normalized read-only view over any saved GMM artifact in this repository."""

    model_path: Path
    preprocessor: Any
    pca_model: Any | None
    gmm: GaussianMixture
    feature_names: list[str]
    best_params: dict[str, Any]
    use_adr: bool
    adr_cap: float | None
    feature_space: str


def _load_gmm_bundle(model_path: Path) -> LoadedGMMBundle:
    """Load a saved GMM pickle (gmm_optuna, gmm_tuned, or baseline gmm) without retraining."""
    saved = joblib.load(model_path)
    if "pipeline" in saved:
        pipeline = saved["pipeline"]
        preprocessor = pipeline.named_steps["preprocessor"]
        pca_model = pipeline.named_steps.get("pca")
        gmm = pipeline.named_steps["gmm"]
        feature_space = "pca" if pca_model is not None else "raw"
    elif "model" in saved and "preprocessor" in saved:
        preprocessor = saved["preprocessor"]
        pca_model = saved.get("pca_model")
        gmm = saved["model"]
        feature_space = str(saved.get("feature_space", "pca" if pca_model else "raw"))
    else:
        raise ValueError(
            f"Unsupported GMM artifact format at {model_path}: keys={sorted(saved.keys())}"
        )

    best_params = dict(saved.get("best_params") or {})
    if not best_params:
        best_params = {
            "n_components": int(saved.get("n_components", gmm.n_components)),
            "covariance_type": str(saved.get("covariance_type", gmm.covariance_type)),
            "reg_covar": float(gmm.reg_covar),
            "init_params": str(gmm.init_params),
            "n_init": int(gmm.n_init),
            "max_iter": int(gmm.max_iter),
            "tol": float(gmm.tol),
        }

    feature_names = list(saved["feature_names"])
    return LoadedGMMBundle(
        model_path=Path(model_path),
        preprocessor=preprocessor,
        pca_model=pca_model,
        gmm=gmm,
        feature_names=feature_names,
        best_params=best_params,
        use_adr=bool(saved.get("use_adr", USE_ADR)),
        adr_cap=saved.get("adr_cap"),
        feature_space=feature_space,
    )


def _transform_and_predict(
    bundle: LoadedGMMBundle, df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transform bookings through the saved preprocessor/PCA and score with the saved GMM."""
    data = df
    if any(col not in data.columns for col in bundle.feature_names):
        data = engineer_features(data, use_adr=bundle.use_adr, adr_cap=bundle.adr_cap)
    elif bundle.use_adr and bundle.adr_cap is not None and "ADR" in data.columns:
        data = data.copy()
        data["ADR_clipped"] = data["ADR"].clip(lower=0, upper=bundle.adr_cap)

    X_raw = as_dense_float(bundle.preprocessor.transform(data[bundle.feature_names]))
    X_model = (
        as_dense_float(bundle.pca_model.transform(X_raw))
        if bundle.pca_model is not None
        else X_raw
    )
    labels = bundle.gmm.predict(X_model)
    probs = bundle.gmm.predict_proba(X_model)
    return X_raw, X_model, labels, probs


def _row_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy (nats) of each booking's posterior cluster distribution."""
    clipped = np.clip(probs, 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=1)


def _extract_full_covariances(gmm: GaussianMixture) -> np.ndarray:
    """Return per-component (K, D, D) covariance matrices regardless of covariance_type."""
    k = int(gmm.n_components)
    d = int(gmm.means_.shape[1])
    cov_type = str(gmm.covariance_type)
    covs = gmm.covariances_

    if cov_type == "full":
        return np.asarray(covs, dtype=float)
    if cov_type == "tied":
        base = np.asarray(covs, dtype=float)
        return np.repeat(base[None, :, :], k, axis=0)
    if cov_type == "diag":
        return np.array([np.diag(covs[i]) for i in range(k)], dtype=float)
    if cov_type == "spherical":
        return np.array([np.eye(d) * float(covs[i]) for i in range(k)], dtype=float)
    raise ValueError(f"Unsupported GMM covariance_type: {cov_type!r}")


def _assign_persona(row: pd.Series) -> tuple[str, str]:
    """Derive a concise business persona name & strategy note from cluster characteristics."""
    lead = float(row["LeadTime_mean"])
    nights = float(row["TotalNights_mean"])
    wknd = float(row["HasWeekend_pct"])
    req = float(row["HasSpecialReq_pct"])
    cancel = float(row["CancelRate_pct_posthoc"])

    if lead < 25:
        if wknd >= 50:
            if req >= 50:
                return (
                    "Engaged Last-Minute Weekend",
                    "High-ADR, low-cancel short-notice leisure stays; prioritize room upgrades, "
                    "late-checkout upsells, and fast request fulfillment.",
                )
            return (
                "Unengaged Last-Minute Weekend",
                "Price-sensitive spontaneous weekend stays with low cancel risk; convert with "
                "targeted mobile direct offers and breakfast/parking add-ons.",
            )
        if req >= 50:
            return (
                "Engaged Last-Minute Weekday",
                "Lowest cancellation risk (~10%); short business/city trips with explicit "
                "needs—use express check-in and corporate/repeat-guest loyalty perks.",
            )
        return (
            "Unengaged Last-Minute Weekday",
            "Very short solo/transit weekday stays booked ~3 days ahead; keep flexible direct "
            "rates and streamlined self-check-in.",
        )

    stay_label = (
        "Long Weekend"
        if (wknd >= 50 and nights >= 3.5)
        else ("Weekend" if wknd >= 50 else "Weekday")
    )
    if req >= 50:
        return (
            f"Engaged Advance {stay_label}",
            "High ADR & strong guest commitment (~24-25% cancel vs ~46% unengaged); protect "
            "revenue via pre-arrival request confirmation and targeted upsells.",
        )
    if cancel >= 38:
        return (
            f"High-Risk Advance {stay_label}",
            "Booked ~3+ months ahead with zero special requests (~46% cancel rate); enforce "
            "tiered deposit rules, pre-arrival reconfirmation nudges, and overbooking buffers.",
        )
    return (
        f"Unengaged Advance {stay_label}",
        "Advance bookings with no special requests; send pre-stay engagement prompts to lock in "
        "commitment and monitor cancellation drift.",
    )


def _disambiguate_personas(personas: list[str]) -> list[str]:
    """Ensure every cluster gets a unique persona label even for larger k models."""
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
    probs: np.ndarray,
    gmm: GaussianMixture,
    borderline_threshold: float = 0.80,
) -> pd.DataFrame:
    """Compute comprehensive numerical, probabilistic, and post-hoc business metrics per cluster."""
    d = df_eval.copy().reset_index(drop=True)
    d["Cluster"] = labels
    d["EstimatedRevenue"] = d["ADR"] * d["TotalNights"]
    d["MaxProb"] = probs.max(axis=1)
    d["IsBorderline"] = (d["MaxProb"] < borderline_threshold).astype(float)
    d["Entropy"] = _row_entropy(probs)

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
            "mean_max_prob": ("MaxProb", "mean"),
            "borderline_pct": ("IsBorderline", lambda s: 100.0 * s.mean()),
            "mean_entropy": ("Entropy", "mean"),
            "ADR_mean_posthoc": ("ADR", "mean"),
            "ADR_median_posthoc": ("ADR", "median"),
            "EstRevenue_mean_posthoc": ("EstimatedRevenue", "mean"),
            "CancelRate_pct_posthoc": ("IsCanceled", lambda s: 100.0 * s.mean()),
        }
    )

    agg = d.groupby("Cluster").agg(**agg_spec)
    agg.insert(1, "share_pct", 100.0 * agg["n_bookings"] / len(d))
    agg.insert(
        2,
        "gmm_weight_pct",
        [100.0 * float(gmm.weights_[int(cid)]) for cid in agg.index],
    )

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
            digits = 4 if col in ("mean_max_prob", "mean_entropy") else 2
            agg[col] = agg[col].round(digits)
    return agg


def _find_cluster_medoids(
    X_model: np.ndarray,
    df_eval: pd.DataFrame,
    labels: np.ndarray,
    probs: np.ndarray,
    gmm: GaussianMixture,
) -> pd.DataFrame:
    """Find the real validation booking closest to each Gaussian mean in model space."""
    rows: list[dict[str, Any]] = []
    df_reset = df_eval.reset_index(drop=True)
    means = gmm.means_

    for cid in range(int(gmm.n_components)):
        idx = np.where(labels == cid)[0]
        if len(idx) == 0:
            continue
        dists = cdist(X_model[idx], means[cid : cid + 1], metric="euclidean").ravel()
        best_i = int(idx[int(np.argmin(dists))])
        rec = df_reset.iloc[best_i]
        rows.append(
            {
                "Cluster": int(cid),
                "medoid_val_index": best_i,
                "medoid_posterior_prob": round(float(probs[best_i, cid]), 4),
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


def _build_uncertainty_and_overlap(
    labels: np.ndarray,
    probs: np.ndarray,
    gmm: GaussianMixture,
    persona_map: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize posterior confidence, borderline share, and soft-boundary cluster overlap."""
    k = int(gmm.n_components)
    max_probs = probs.max(axis=1)
    entropies = _row_entropy(probs)

    # Row i, col j = mean posterior probability of component j for bookings assigned to i
    overlap_mat = np.zeros((k, k), dtype=float)
    rows: list[dict[str, Any]] = []
    for cid in range(k):
        mask = labels == cid
        if not np.any(mask):
            continue
        sub_probs = probs[mask]
        mean_vec = sub_probs.mean(axis=0)
        overlap_mat[cid] = mean_vec

        other_vec = mean_vec.copy()
        other_vec[cid] = -1.0
        runner_up = int(np.argmax(other_vec))
        runner_up_pct = float(100.0 * other_vec[runner_up])

        sub_max = max_probs[mask]
        sub_ent = entropies[mask]
        rows.append(
            {
                "Cluster": int(cid),
                "Persona": persona_map.get(cid, f"Cluster {cid}"),
                "n_bookings": int(mask.sum()),
                "gmm_weight_pct": round(100.0 * float(gmm.weights_[cid]), 2),
                "empirical_share_pct": round(100.0 * float(mask.mean()), 2),
                "mean_max_prob": round(float(sub_max.mean()), 4),
                "p10_max_prob": round(float(np.quantile(sub_max, 0.10)), 4),
                "borderline_lt80_pct": round(float(100.0 * (sub_max < 0.80).mean()), 2),
                "borderline_lt60_pct": round(float(100.0 * (sub_max < 0.60).mean()), 2),
                "mean_entropy": round(float(sub_ent.mean()), 4),
                "top_overlap_cluster": runner_up,
                "top_overlap_persona": persona_map.get(runner_up, f"Cluster {runner_up}"),
                "avg_runnerup_prob_pct": round(runner_up_pct, 2),
            }
        )

    overlap_df = pd.DataFrame(
        (overlap_mat * 100.0).round(2),
        index=[f"C{i}" for i in range(k)],
        columns=[f"C{j}" for j in range(k)],
    )
    overlap_df.index.name = "AssignedCluster"
    return pd.DataFrame(rows), overlap_df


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
    train_probs: np.ndarray,
    df_val: pd.DataFrame,
    val_labels: np.ndarray,
    val_probs: np.ndarray,
    df_holdout: pd.DataFrame,
    holdout_labels: np.ndarray,
    persona_map: dict[int, str],
) -> tuple[pd.DataFrame, float, float]:
    """Compare cluster shares and outcomes across Train (70%), Val (20%), and Holdout (10%)."""
    all_ids = sorted(
        set(np.unique(train_labels))
        .union(set(np.unique(val_labels)))
        .union(set(np.unique(holdout_labels)))
    )
    tr_max = train_probs.max(axis=1)
    va_max = val_probs.max(axis=1)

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
                "train_mean_prob": round(float(tr_max[tr_m].mean()), 4) if tr_m.any() else np.nan,
                "val_mean_prob": round(float(va_max[va_m].mean()), 4) if va_m.any() else np.nan,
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
        ("mean_max_prob", "GMM Conf."),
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

    fig_h = max(5.2, 0.62 * len(profile_df) + 1.4)
    fig, ax = plt.subplots(figsize=(13.2, fig_h))
    im = ax.imshow(z, cmap="RdBu_r", vmin=-2.0, vmax=2.0, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=28, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            raw_val = mat[i, j]
            if cols[j][0] == "mean_max_prob":
                txt = f"{raw_val:.3f}"
            elif abs(raw_val) >= 10:
                txt = f"{raw_val:.1f}"
            else:
                txt = f"{raw_val:.2f}"
            color = "white" if abs(z[i, j]) > 1.15 else "black"
            ax.text(
                j, i, txt, ha="center", va="center", color=color, fontsize=8.3, fontweight="bold"
            )

    ax.set_title("GMM Cluster Profile Heatmap (Colors = Z-Score, Numbers = Actual Means)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Z-score relative to cluster average")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_posthoc_outcomes(
    profile_df: pd.DataFrame, overall_adr: float, overall_cancel: float, out_path: Path
) -> None:
    """Side-by-side post-hoc Cancellation Rate and Mean ADR per GMM cluster."""
    labels = [f"C{int(r.Cluster)}\n{r.Persona}" for r in profile_df.itertuples()]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))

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
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=7.8)
    ax.set_ylabel("Cancellation Rate (%)")
    ax.set_title("GMM Post-Hoc Cancellation Rate by Cluster")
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
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0},
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=7.8)
    ax.set_ylabel("Mean ADR (€)")
    ax.set_title("GMM Post-Hoc Mean ADR by Cluster")
    ax.set_ylim(0, max(adrs) * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_numeric_boxplots(
    df_val: pd.DataFrame, labels: np.ndarray, cluster_ids: list[int], out_path: Path
) -> None:
    """Boxplots of LeadTime, TotalNights, and post-hoc ADR across GMM clusters."""
    d = df_val.copy().reset_index(drop=True)
    d["Cluster"] = labels

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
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

    fig.suptitle("GMM Cluster Feature Distributions (Validation Set, fliers hidden)", y=1.02)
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
        ax.set_title(f"{col} Breakdown by GMM Cluster (%)")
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
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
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
        rotation=24,
        ha="right",
        fontsize=8,
    )
    ax.set_ylabel("Cluster Share (%)")
    ax.set_title(
        f"GMM Cluster Share Stability Across Splits "
        f"(Val TV Drift = {tv_val:.4f}, Holdout TV Drift = {tv_holdout:.4f})"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_posterior_confidence(
    uncertainty_df: pd.DataFrame, overlap_df: pd.DataFrame, out_path: Path
) -> None:
    """GMM-specific chart: posterior confidence/borderline rate + soft-assignment overlap matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))

    # Left: Mean posterior confidence & borderline (<0.80) booking percentage
    ax = axes[0]
    x = np.arange(len(uncertainty_df))
    conf_pct = uncertainty_df["mean_max_prob"].to_numpy() * 100.0
    bord_pct = uncertainty_df["borderline_lt80_pct"].to_numpy()

    w = 0.38
    b1 = ax.bar(
        x - w / 2,
        conf_pct,
        width=w,
        label="Mean Max Posterior Prob (%)",
        color="#2b6cb0",
        edgecolor="black",
    )
    b2 = ax.bar(
        x + w / 2,
        bord_pct,
        width=w,
        label="Borderline Bookings (p < 0.80, %)",
        color="#dd6b20",
        edgecolor="black",
    )
    for bar, v in zip(b1, conf_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.0,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    for bar, v in zip(b2, bord_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.0,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"C{int(r.Cluster)}\n{r.Persona}" for r in uncertainty_df.itertuples()],
        rotation=26,
        ha="right",
        fontsize=7.8,
    )
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 114)
    ax.set_title("GMM Posterior Assignment Confidence & Borderline Share")
    ax.legend(loc="upper right", fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    # Right: Soft-assignment probability overlap heatmap
    ax2 = axes[1]
    mat = overlap_df.to_numpy(dtype=float)
    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
    ax2.set_xticks(np.arange(len(overlap_df.columns)))
    ax2.set_xticklabels(overlap_df.columns, fontsize=9)
    ax2.set_yticks(np.arange(len(overlap_df.index)))
    ax2.set_yticklabels(overlap_df.index, fontsize=9)
    ax2.set_xlabel("Posterior Component Probability (%)")
    ax2.set_ylabel("Hard-Assigned Cluster")
    ax2.set_title("GMM Soft-Assignment Overlap Matrix (Mean Row Probabilities %)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if val >= 0.5 or i == j:
                txt_color = "white" if val > 55 else "black"
                ax2.text(
                    j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=8
                )
    cbar = fig.colorbar(im, ax=ax2, shrink=0.85)
    cbar.set_label("Mean Posterior Probability (%)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_2d_pca_ellipses(
    X_model: np.ndarray,
    labels: np.ndarray,
    gmm: GaussianMixture,
    persona_map: dict[int, str],
    out_path: Path,
) -> None:
    """Plot 2D PCA projection of validation bookings with Gaussian means and 1.5-sigma ellipses."""
    if X_model.shape[1] == 2:
        X_2d = X_model
        M_2d = gmm.means_
        W = np.eye(2)
        ev_labels = ("Dim 1", "Dim 2")
    else:
        pca = PCA(n_components=2, random_state=SEED)
        X_2d = pca.fit_transform(X_model)
        M_2d = pca.transform(gmm.means_)
        W = pca.components_
        ev = pca.explained_variance_ratio_ * 100.0
        ev_labels = (f"PC1 ({ev[0]:.1f}% var)", f"PC2 ({ev[1]:.1f}% var)")

    covs_full = _extract_full_covariances(gmm)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(10.2, 6.8))
    k = int(gmm.n_components)
    for cid in range(k):
        mask = labels == cid
        color = cmap(cid % 10)
        label_txt = f"C{cid}: {persona_map.get(cid, f'Cluster {cid}')}"
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1], s=9, alpha=0.35, color=color, label=label_txt
        )
        # Project covariance matrix into 2D PCA plane: W @ Sigma_k @ W.T
        cov_2d = W @ covs_full[cid] @ W.T
        eigvals, eigvecs = np.linalg.eigh(cov_2d)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 1e-8)
        eigvecs = eigvecs[:, order]
        angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
        # 1.5-sigma ellipse (2 * 1.5 * sqrt(lambda))
        width, height = 3.0 * np.sqrt(eigvals)
        ell = Ellipse(
            xy=(float(M_2d[cid, 0]), float(M_2d[cid, 1])),
            width=float(width),
            height=float(height),
            angle=angle,
            edgecolor=color,
            facecolor="none",
            linewidth=2.0,
            linestyle="-",
        )
        ax.add_patch(ell)
        ax.scatter(
            M_2d[cid, 0],
            M_2d[cid, 1],
            color="black",
            marker="X",
            s=110,
            edgecolor="white",
            linewidth=1.1,
            zorder=5,
        )
        ax.text(
            M_2d[cid, 0] + 0.05,
            M_2d[cid, 1] + 0.05,
            f"C{cid}",
            fontsize=9,
            fontweight="bold",
            color="black",
            zorder=6,
        )

    ax.set_xlabel(ev_labels[0])
    ax.set_ylabel(ev_labels[1])
    ax.set_title(
        f"GMM Validation Clusters in 2D PCA Space "
        f"(k={k}, cov='{gmm.covariance_type}', 1.5σ Component Ellipses)"
    )
    ax.legend(fontsize=7.8, loc="center left", bbox_to_anchor=(1.02, 0.5), markerscale=2.0)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_summary(
    bundle: LoadedGMMBundle,
    metrics: dict[str, Any],
    profile_df: pd.DataFrame,
    medoid_df: pd.DataFrame,
    uncertainty_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write a clean, human-readable Markdown persona & probabilistic profile report."""
    merged = (
        profile_df.merge(medoid_df, on="Cluster", how="left")
        .merge(
            uncertainty_df[
                [
                    "Cluster",
                    "p10_max_prob",
                    "borderline_lt60_pct",
                    "top_overlap_cluster",
                    "top_overlap_persona",
                    "avg_runnerup_prob_pct",
                ]
            ],
            on="Cluster",
            how="left",
        )
    )

    lines = [
        "# Optuna-Tuned Gaussian Mixture Model (GMM) — Cluster Profile Report",
        "",
        f"- **Saved Artifact:** `{bundle.model_path.name}` *(loaded directly, zero retraining)*",
        f"- **Model Hyperparameters:** `{bundle.best_params}`",
        f"- **Clustering Features:** `{bundle.feature_names}` (space: `{bundle.feature_space}`)",
        (
            f"- **Validation Set Metrics (n = {int(profile_df['n_bookings'].sum()):,}):** "
            f"Silhouette = **`{metrics['val_silhouette']:.4f}`**, "
            f"Davies-Bouldin = **`{metrics['val_davies_bouldin']:.4f}`**, "
            f"Calinski-Harabasz = **`{metrics['val_calinski_harabasz']:.2f}`**, "
            f"Avg Log-Likelihood = **`{metrics['val_avg_log_likelihood']:.4f}`**, "
            f"Validation BIC = **`{metrics['val_bic']:.1f}`**."
        ),
        (
            f"- **Probabilistic Certainty:** Mean Max Posterior Probability = "
            f"**`{metrics['val_mean_max_prob']:.4f}`**, "
            f"Borderline Bookings (`p < 0.80`) = **`{metrics['val_borderline_lt80_pct']:.2f}%`**, "
            f"Mean Assignment Entropy = **`{metrics['val_mean_entropy']:.4f}`** nats."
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
                    f"({r.share_pct:.1f}% val share / {r.gmm_weight_pct:.1f}% GMM weight, "
                    f"n = {int(r.n_bookings):,})"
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
                    f"- **GMM Probabilistic Fit:** Mean Max Posterior = `{r.mean_max_prob:.4f}` "
                    f"(10th pct `{r.p10_max_prob:.4f}`), Borderline (`p < 0.80`) = "
                    f"`{r.borderline_pct:.1f}%`, Closest Soft-Overlap Partner = "
                    f"`C{int(r.top_overlap_cluster)} ({r.top_overlap_persona})` "
                    f"(`{r.avg_runnerup_prob_pct:.2f}%` mean runner-up prob)."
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
                    f"ADR=`€{r.medoid_ADR_posthoc:.2f}`, Posterior=`{r.medoid_posterior_prob:.4f}`."
                ),
                f"- **Recommended Action:** {r.BusinessStrategy}",
                "",
            ]
        )

    lines.extend(
        [
            "## Probabilistic Uncertainty & Soft-Boundary Overlap",
            "",
        ]
    )
    u_headers = [
        "Cluster",
        "Persona",
        "gmm_weight_pct",
        "empirical_share_pct",
        "mean_max_prob",
        "borderline_lt80_pct",
        "mean_entropy",
        "top_overlap_cluster",
        "top_overlap_persona",
        "avg_runnerup_prob_pct",
    ]
    lines.append("| " + " | ".join(u_headers) + " |")
    lines.append("| " + " | ".join("---" for _ in u_headers) + " |")
    for _, urow in uncertainty_df.iterrows():
        lines.append("| " + " | ".join(str(urow[h]) for h in u_headers) + " |")

    lines.extend(["", "## Train vs. Validation vs. Holdout Stability", ""])
    s_headers = [
        "Cluster",
        "Persona",
        "train_share_pct",
        "val_share_pct",
        "holdout_share_pct",
        "val_minus_train_pct",
        "train_ADR_posthoc",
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


def run_gmm_profiling(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    data_path: Path = DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Load saved GMM artifact without retraining and generate complete profiling deliverables."""
    output_dir = Path(output_dir)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_gmm_bundle(Path(model_path))
    _, (df_train, df_val, df_holdout), _ = load_phase1_data(data_path)

    # Transform & score strictly with the saved fitted model (zero retraining)
    _, _, train_labels, train_probs = _transform_and_predict(bundle, df_train)
    X_val_raw, X_val_model, val_labels, val_probs = _transform_and_predict(bundle, df_val)
    _, _, holdout_labels, _ = _transform_and_predict(bundle, df_holdout)

    # Unsupervised & probabilistic validation metrics
    n_active = len(np.unique(val_labels))
    if 2 <= n_active < len(X_val_raw):
        val_sil = float(
            silhouette_score(
                X_val_raw,
                val_labels,
                sample_size=min(3000, len(X_val_raw)),
                random_state=seed,
            )
        )
        val_db = float(davies_bouldin_score(X_val_raw, val_labels))
        val_ch = float(calinski_harabasz_score(X_val_raw, val_labels))
    else:
        val_sil, val_db, val_ch = float("nan"), float("nan"), float("nan")

    val_max_probs = val_probs.max(axis=1)
    val_entropies = _row_entropy(val_probs)

    profile_df = _build_numeric_profile(df_val, val_labels, val_probs, bundle.gmm)
    medoid_df = _find_cluster_medoids(X_val_model, df_val, val_labels, val_probs, bundle.gmm)
    cat_long_df, cat_tables = _build_categorical_tables(df_val, val_labels)

    persona_map = dict(zip(profile_df["Cluster"].astype(int), profile_df["Persona"]))
    uncertainty_df, overlap_df = _build_uncertainty_and_overlap(
        val_labels, val_probs, bundle.gmm, persona_map
    )
    stability_df, tv_val, tv_holdout = _build_stability_table(
        df_train,
        train_labels,
        train_probs,
        df_val,
        val_labels,
        val_probs,
        df_holdout,
        holdout_labels,
        persona_map,
    )

    metrics: dict[str, Any] = {
        "model_file": str(bundle.model_path.name),
        "n_components": int(bundle.gmm.n_components),
        "covariance_type": str(bundle.gmm.covariance_type),
        "feature_space": bundle.feature_space,
        "val_n_bookings": int(len(df_val)),
        "val_silhouette": round(val_sil, 4),
        "val_davies_bouldin": round(val_db, 4),
        "val_calinski_harabasz": round(val_ch, 2),
        "val_avg_log_likelihood": round(float(bundle.gmm.score(X_val_model)), 4),
        "val_bic": round(float(bundle.gmm.bic(X_val_model)), 1),
        "val_aic": round(float(bundle.gmm.aic(X_val_model)), 1),
        "val_mean_max_prob": round(float(val_max_probs.mean()), 4),
        "val_median_max_prob": round(float(np.median(val_max_probs)), 4),
        "val_borderline_lt80_pct": round(float(100.0 * (val_max_probs < 0.80).mean()), 2),
        "val_mean_entropy": round(float(val_entropies.mean()), 4),
        "tv_drift_train_val": round(tv_val, 4),
        "tv_drift_train_holdout": round(tv_holdout, 4),
    }

    # Save CSVs & Markdown summary
    pd.DataFrame([metrics]).to_csv(output_dir / "gmm_validation_metrics.csv", index=False)
    profile_df.to_csv(output_dir / "gmm_numeric_profiles.csv", index=False)
    medoid_df.to_csv(output_dir / "gmm_cluster_medoids.csv", index=False)
    cat_long_df.to_csv(output_dir / "gmm_categorical_profiles.csv", index=False)
    uncertainty_df.to_csv(output_dir / "gmm_probabilistic_uncertainty.csv", index=False)
    overlap_df.to_csv(output_dir / "gmm_soft_overlap_matrix.csv")
    stability_df.to_csv(output_dir / "gmm_train_vs_val_stability.csv", index=False)
    _write_markdown_summary(
        bundle,
        metrics,
        profile_df,
        medoid_df,
        uncertainty_df,
        stability_df,
        output_dir / "gmm_profile_summary.md",
    )

    # Save 7 profiling figures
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
    _plot_train_val_stability(
        stability_df, tv_val, tv_holdout, fig_dir / "05_train_vs_val_shares.png"
    )
    _plot_posterior_confidence(
        uncertainty_df, overlap_df, fig_dir / "06_gmm_posterior_confidence.png"
    )
    _plot_2d_pca_ellipses(
        X_val_model, val_labels, bundle.gmm, persona_map, fig_dir / "07_gmm_2d_pca_ellipses.png"
    )

    print("=== GMM Cluster Profiling Complete (No Retraining) ===")
    print("Model loaded:", bundle.model_path)
    print("Best params: ", bundle.best_params)
    print(
        f"Val Silhouette: {metrics['val_silhouette']:.4f} | "
        f"DB: {metrics['val_davies_bouldin']:.4f} | "
        f"CH: {metrics['val_calinski_harabasz']:.2f} | "
        f"Mean Max Prob: {metrics['val_mean_max_prob']:.4f}"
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
        "mean_max_prob",
        "ADR_mean_posthoc",
        "EstRevenue_mean_posthoc",
        "CancelRate_pct_posthoc",
        "Top_MarketSegment",
    ]
    print("--- Numerical & Post-Hoc Profiles (Validation Set) ---")
    print(profile_df[display_cols].to_string(index=False))

    print("\n--- GMM Probabilistic Confidence & Soft-Overlap Partners ---")
    print(
        uncertainty_df[
            [
                "Cluster",
                "Persona",
                "gmm_weight_pct",
                "empirical_share_pct",
                "mean_max_prob",
                "borderline_lt80_pct",
                "top_overlap_cluster",
                "avg_runnerup_prob_pct",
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
                "val_ADR_posthoc",
                "val_CancelPct_posthoc",
            ]
        ].to_string(index=False)
    )

    print("\nSaved GMM profiling outputs to:", output_dir.resolve())
    return {
        "metrics": metrics,
        "profile": profile_df,
        "medoids": medoid_df,
        "uncertainty": uncertainty_df,
        "overlap": overlap_df,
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
    run_gmm_profiling(
        model_path=args.model,
        data_path=args.data,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
