"""Run Nezar-inspired cluster representativeness evaluation on Phase 1 bookings or a fixture.

Evaluates one training medoid per cluster across the repository's clustering pipelines
(K-Means, GMM, E-Means, Agglomerative, HDBSCAN, and Spearman average-linkage),
comparing against matched-k random-one-per-cluster and partition-free global baselines
on held-out splits in both within-feature-space and independent measurement views.

Usage:
    python main.py representativeness
    python main.py representativeness --verify-fixture
    python src/hotel_booking/clustering/run_representativeness.py --models kmeans gmm emeans
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import (
    CAT_MODE,
    DATA_PATH,
    GMM_REG_COVAR,
    N_SAMPLE,
    OUTPUT_DIR,
    SEED,
    THRESHOLDS,
    USE_ADR,
    USE_LOG,
)
from hotel_booking.clustering.model.agglomerative_optuna import AgglomerativeCentroidModel
from hotel_booking.clustering.model.emeans_model import EMeans
from hotel_booking.clustering.model.validation import spearman_condensed
from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    build_preprocessor,
    load_phase1_data,
)
from hotel_booking.evaluation.representativeness import (
    EvaluationView,
    RepresentativenessResult,
    assign_by_nearest_centroid,
    assign_by_nearest_medoid,
    build_matched_k_comparison,
    build_phase1_independent_views,
    evaluate_representativeness,
    select_cluster_medoids,
)

DEFAULT_OUTPUT_DIR = OUTPUT_DIR / "representativeness"
DEFAULT_K_VALUES: tuple[int, ...] = (3, 4, 5, 6, 8)
DEFAULT_HDBSCAN_FRACS: tuple[float, ...] = (0.04, 0.06, 0.08, 0.12)
AVAILABLE_MODELS: tuple[str, ...] = (
    "kmeans",
    "gmm",
    "emeans",
    "agglomerative",
    "hdbscan",
    "spearman",
)


def _subsample_indices(n: int, max_n: int, seed: int) -> np.ndarray:
    """Deterministically subsample up to ``max_n`` sorted indices."""
    if n <= max_n:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False)).astype(int)


def _fit_and_evaluate_config(
    *,
    model_family: str,
    params: dict[str, Any],
    X_train: np.ndarray,
    X_eval: np.ndarray,
    sample_ids_train: list[Any],
    independent_views: list[EvaluationView],
    split_name: str,
    n_baseline_repeats: int,
    seed: int,
    agg_sample_size: int,
    hdbscan_sample_size: int,
    spearman_sample_size: int,
) -> RepresentativenessResult:
    """Fit one clustering configuration strictly on train and evaluate on held-out."""
    if model_family == "kmeans":
        k = int(params["k"])
        est = KMeans(n_clusters=k, random_state=seed, n_init=10)
        train_labels = est.fit_predict(X_train)
        eval_labels = est.predict(X_eval)
        return evaluate_representativeness(
            X_train_cluster=X_train,
            X_eval_cluster=X_eval,
            train_labels=train_labels,
            eval_labels=eval_labels,
            cluster_metric="euclidean",
            sample_ids_train=sample_ids_train,
            independent_views=independent_views,
            assignment_rule="native_predict (KMeans nearest centroid)",
            uses_nearest_medoid_assignment=False,
            n_baseline_repeats=n_baseline_repeats,
            seed=seed,
            config_name=f"kmeans_k{k}",
            model_name="K-Means",
            split_name=split_name,
            extra_metadata={"requested_k": k},
        )

    if model_family == "gmm":
        k = int(params["k"])
        cov = str(params.get("covariance_type", "full"))
        est = GaussianMixture(
            n_components=k,
            covariance_type=cov,
            reg_covar=GMM_REG_COVAR,
            n_init=3,
            random_state=seed,
        )
        est.fit(X_train)
        train_labels = est.predict(X_train)
        eval_labels = est.predict(X_eval)
        return evaluate_representativeness(
            X_train_cluster=X_train,
            X_eval_cluster=X_eval,
            train_labels=train_labels,
            eval_labels=eval_labels,
            cluster_metric="euclidean",
            sample_ids_train=sample_ids_train,
            independent_views=independent_views,
            assignment_rule=f"native_predict (GMM {cov} max posterior)",
            uses_nearest_medoid_assignment=False,
            n_baseline_repeats=n_baseline_repeats,
            seed=seed,
            config_name=f"gmm_{cov}_k{k}",
            model_name="GMM",
            split_name=split_name,
            extra_metadata={"requested_k": k, "covariance_type": cov},
        )

    if model_family == "emeans":
        k = int(params["k"])
        est = EMeans(n_clusters=k, max_epochs=5, random_state=seed)
        train_labels = est.fit_predict(X_train)
        eval_labels = est.predict(X_eval)
        return evaluate_representativeness(
            X_train_cluster=X_train,
            X_eval_cluster=X_eval,
            train_labels=train_labels,
            eval_labels=eval_labels,
            cluster_metric="euclidean",
            sample_ids_train=sample_ids_train,
            independent_views=independent_views,
            assignment_rule="native_predict (EMeans nearest centroid)",
            uses_nearest_medoid_assignment=False,
            n_baseline_repeats=n_baseline_repeats,
            seed=seed,
            config_name=f"emeans_k{k}",
            model_name="E-Means",
            split_name=split_name,
            extra_metadata={"requested_k": k},
        )

    if model_family == "agglomerative":
        k = int(params["k"])
        link = str(params.get("linkage", "ward"))
        metric = str(params.get("metric", "euclidean"))
        est = AgglomerativeCentroidModel(
            n_clusters=k,
            linkage=link,
            metric=metric,
            sample_size=agg_sample_size,
            random_state=seed,
        )
        est.fit(X_train)
        # Fit labels strictly on the training subsample that built the dendrogram,
        # and assign held-out rows to nearest training cluster centroid.
        sub_idx = est.sample_indices_
        X_tr_sub = X_train[sub_idx]
        tr_sub_labels = est.sample_labels_
        ids_sub = [sample_ids_train[i] for i in sub_idx]
        sub_views = [
            EvaluationView(
                name=v.name,
                is_independent=v.is_independent,
                description=v.description,
                metric=v.metric,
                X_train=None if v.X_train is None else v.X_train[sub_idx],
                X_eval=v.X_eval,
                feature_names=v.feature_names,
            )
            for v in independent_views
        ]
        eval_labels, rule = assign_by_nearest_centroid(
            X_tr_sub, tr_sub_labels, X_eval, metric=metric
        )
        return evaluate_representativeness(
            X_train_cluster=X_tr_sub,
            X_eval_cluster=X_eval,
            train_labels=tr_sub_labels,
            eval_labels=eval_labels,
            cluster_metric=metric,
            sample_ids_train=ids_sub,
            independent_views=sub_views,
            assignment_rule=f"Agglomerative({link}) + {rule}",
            uses_nearest_medoid_assignment=False,
            n_baseline_repeats=n_baseline_repeats,
            seed=seed,
            config_name=f"agglomerative_{link}_k{k}",
            model_name=f"Agglomerative ({link})",
            split_name=split_name,
            extra_metadata={"requested_k": k, "linkage": link},
        )

    if model_family == "hdbscan":
        frac = float(params["min_cluster_size_frac"])
        min_samples = int(params.get("min_samples", 15))
        radius_q = float(params.get("max_radius_quantile", 0.99))
        sub_idx = _subsample_indices(len(X_train), hdbscan_sample_size, seed)
        X_tr_sub = X_train[sub_idx]
        ids_sub = [sample_ids_train[i] for i in sub_idx]
        mcs = max(20, int(round(len(X_tr_sub) * frac)))
        mcs = min(mcs, max(2, len(X_tr_sub) - 1))
        ms = min(max(2, min_samples), mcs)
        est = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean", copy=True)
        tr_sub_labels = est.fit_predict(X_tr_sub)
        sub_views = [
            EvaluationView(
                name=v.name,
                is_independent=v.is_independent,
                description=v.description,
                metric=v.metric,
                X_train=None if v.X_train is None else v.X_train[sub_idx],
                X_eval=v.X_eval,
                feature_names=v.feature_names,
            )
            for v in independent_views
        ]
        eval_labels, rule = assign_by_nearest_centroid(
            X_tr_sub,
            tr_sub_labels,
            X_eval,
            metric="euclidean",
            noise_label=-1,
            max_radius_quantile=radius_q,
        )
        return evaluate_representativeness(
            X_train_cluster=X_tr_sub,
            X_eval_cluster=X_eval,
            train_labels=tr_sub_labels,
            eval_labels=eval_labels,
            cluster_metric="euclidean",
            sample_ids_train=ids_sub,
            independent_views=sub_views,
            assignment_rule=f"HDBSCAN + {rule}",
            uses_nearest_medoid_assignment=False,
            noise_label=-1,
            n_baseline_repeats=n_baseline_repeats,
            seed=seed,
            config_name=f"hdbscan_mcs{int(round(frac * 100))}pct",
            model_name="HDBSCAN",
            split_name=split_name,
            extra_metadata={"min_cluster_size_frac": frac, "min_samples": ms},
        )

    if model_family == "spearman":
        theta = float(params["theta"])
        sub_idx = _subsample_indices(len(X_train), spearman_sample_size, seed)
        scaler = MinMaxScaler()
        X_tr_sub = scaler.fit_transform(X_train[sub_idx])
        X_ev_scaled = scaler.transform(X_eval)
        ids_sub = [sample_ids_train[i] for i in sub_idx]
        condensed = spearman_condensed(X_tr_sub)
        tree = linkage(condensed, method="average")
        tr_sub_labels = fcluster(tree, t=1.0 - theta, criterion="distance")
        medoids = select_cluster_medoids(
            X_tr_sub,
            tr_sub_labels,
            metric="spearman",
            sample_ids=ids_sub,
        )
        eval_labels, rule = assign_by_nearest_medoid(
            X_tr_sub, medoids, X_ev_scaled, metric="spearman"
        )
        sub_views = [
            EvaluationView(
                name=v.name,
                is_independent=v.is_independent,
                description=v.description,
                metric=v.metric,
                X_train=None if v.X_train is None else v.X_train[sub_idx],
                X_eval=v.X_eval,
                feature_names=v.feature_names,
            )
            for v in independent_views
        ]
        return evaluate_representativeness(
            X_train_cluster=X_tr_sub,
            X_eval_cluster=X_ev_scaled,
            train_labels=tr_sub_labels,
            eval_labels=eval_labels,
            cluster_metric="spearman",
            sample_ids_train=ids_sub,
            independent_views=sub_views,
            assignment_rule=f"Spearman-Average(theta={theta:.2f}) + {rule}",
            uses_nearest_medoid_assignment=True,
            n_baseline_repeats=n_baseline_repeats,
            seed=seed,
            config_name=f"spearman_theta{int(round(theta * 100))}",
            model_name="Spearman-Average",
            split_name=split_name,
            extra_metadata={"similarity_threshold": theta},
        )

    raise ValueError(f"Unsupported model_family: {model_family!r}")


def _plot_distance_vs_k(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot held-out distance vs. representative count k across views and models."""
    if summary_df.empty:
        return
    views = list(dict.fromkeys(summary_df["view_name"].tolist()))
    n_views = len(views)
    fig, axes = plt.subplots(1, n_views, figsize=(6.2 * n_views, 4.8), squeeze=False)

    for ax, view_name in zip(axes[0], views, strict=True):
        sub = summary_df[summary_df["view_name"] == view_name].copy()
        is_ind = bool(sub["is_independent_view"].iloc[0])
        for model_name, grp in sub.groupby("model_name"):
            grp_sorted = grp.sort_values("n_representatives")
            ax.plot(
                grp_sorted["n_representatives"],
                grp_sorted["nearest_rep_sample_weighted_mean"],
                marker="o",
                linewidth=1.8,
                label=f"{model_name} (medoids)",
            )
        # Plot matched-k global random reference aggregated across configs at each k.
        glob_by_k = (
            sub.groupby("n_representatives")["baseline_global_random_nearest_mean"]
            .mean()
            .reset_index()
        )
        ax.plot(
            glob_by_k["n_representatives"],
            glob_by_k["baseline_global_random_nearest_mean"],
            linestyle="--",
            color="black",
            marker="x",
            linewidth=1.6,
            label="Global random k baseline",
        )
        tag = "Independent view" if is_ind else "Within-feature-space"
        ax.set_title(f"{view_name}\n({tag})")
        ax.set_xlabel("Representative Count (k)")
        ax.set_ylabel("Held-Out Mean Distance (Nearest Rep)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_baseline_comparison(
    baseline_df: pd.DataFrame,
    selected_config: str,
    out_path: Path,
) -> None:
    """Compare medoids vs. matched-k baselines for the selected configuration."""
    sub = baseline_df[
        (baseline_df["config_name"] == selected_config)
        & (baseline_df["scoring_mode"] == "nearest_representative")
    ].copy()
    if sub.empty:
        return

    views = list(dict.fromkeys(sub["view_name"].tolist()))
    selectors = [
        "cluster_medoids",
        "random_per_cluster",
        "global_random",
        "global_farthest_first",
    ]
    labels_map = {
        "cluster_medoids": "Cluster Medoids",
        "random_per_cluster": "Random 1/Cluster",
        "global_random": "Global Random k",
        "global_farthest_first": "Global Farthest-First",
    }
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]

    fig, axes = plt.subplots(1, len(views), figsize=(5.5 * len(views), 4.6), squeeze=False)
    for ax, view_name in zip(axes[0], views, strict=True):
        vsub = sub[sub["view_name"] == view_name].set_index("selector")
        means = [
            float(vsub.loc[s, "sample_weighted_mean"]) if s in vsub.index else np.nan
            for s in selectors
        ]
        sds = [
            float(vsub.loc[s, "sample_weighted_mean_sd"]) if s in vsub.index else 0.0
            for s in selectors
        ]
        x = np.arange(len(selectors))
        ax.bar(
            x,
            means,
            yerr=sds,
            capsize=4,
            color=colors,
            edgecolor="black",
            alpha=0.88,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [labels_map[s] for s in selectors], rotation=20, ha="right", fontsize=8.5
        )
        is_ind = bool(vsub["is_independent_view"].iloc[0])
        tag = "Independent" if is_ind else "Within-feature-space"
        k_val = int(vsub["n_representatives"].iloc[0])
        ax.set_title(f"{view_name} ({tag})\n{selected_config}, k={k_val}")
        ax.set_ylabel("Held-Out Mean Distance (Common Nearest-Rep)")
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_per_cluster_diagnostics(
    per_cluster_df: pd.DataFrame,
    selected_config: str,
    out_path: Path,
) -> None:
    """Plot per-cluster held-out median and 90th-percentile distance to pinpoint failures."""
    sub = per_cluster_df[per_cluster_df["config_name"] == selected_config].copy()
    if sub.empty:
        return

    views = list(dict.fromkeys(sub["view_name"].tolist()))
    fig, axes = plt.subplots(1, len(views), figsize=(5.8 * len(views), 4.6), squeeze=False)
    for ax, view_name in zip(axes[0], views, strict=True):
        vsub = sub[sub["view_name"] == view_name].sort_values("cluster_id")
        x = np.arange(len(vsub))
        w = 0.36
        ax.bar(
            x - w / 2,
            vsub["median_distance"].fillna(0.0),
            width=w,
            color="#4c78a8",
            edgecolor="black",
            label="Median distance",
        )
        ax.bar(
            x + w / 2,
            vsub["p90_distance"].fillna(0.0),
            width=w,
            color="#e45756",
            edgecolor="black",
            label="90th-percentile distance",
        )
        tick_labels = [
            f"C{row.cluster_id}\n(n={int(row.eval_size)})"
            + ("*" if row.is_singleton else "")
            + (" [0]" if row.missing_in_eval else "")
            for row in vsub.itertuples()
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=8)
        is_ind = bool(vsub["is_independent_view"].iloc[0])
        tag = "Independent" if is_ind else "Within-feature-space"
        ax.set_title(f"{view_name} ({tag})\nPer-cluster distances: {selected_config}")
        ax.set_ylabel("Held-Out Distance to Cluster Medoid")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _df_to_markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    """Render a compact Markdown table without requiring optional tabulate dependency."""
    if df.empty:
        return "_(no rows)_"
    shown = df if max_rows is None else df.head(max_rows)
    headers = [str(c) for c in shown.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in shown.iterrows():
        cells = []
        for val in row.tolist():
            if isinstance(val, (float, np.floating)):
                cells.append("NaN" if not np.isfinite(val) else f"{val:.4f}")
            elif isinstance(val, (bool, np.bool_)):
                cells.append("Yes" if val else "No")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_representativeness_report(
    *,
    output_dir: Path,
    title: str,
    summary_df: pd.DataFrame,
    matched_k_df: pd.DataFrame,
    per_cluster_df: pd.DataFrame,
    holdout_df: pd.DataFrame | None,
    view_descriptions: dict[str, tuple[bool, str]],
    selected_configs: list[str],
    selection_note: str,
) -> Path:
    """Write a structured Markdown report explaining views, baselines, and failure modes."""
    lines: list[str] = [f"# {title}", ""]

    lines.append("## 1. Evaluation Views & Leakage Control")
    lines.append("")
    for vname, (is_ind, desc) in view_descriptions.items():
        badge = "Independent evaluation view" if is_ind else "Within-feature-space view"
        lines.append(f"- **`{vname}`** (*{badge}*): {desc}")
    lines.append("")
    lines.append(f"> {selection_note}")
    lines.append("")

    # Explicit warning whenever any evaluated config relies on nearest-medoid assignment.
    medoid_dep = summary_df[summary_df["uses_nearest_medoid_assignment"] == True]  # noqa: E712
    if not medoid_dep.empty:
        flagged = sorted(medoid_dep["config_name"].unique().tolist())
        lines.append("## 2. Assignment Rule & Nearest-Medoid Dependence Disclosure")
        lines.append("")
        lines.append(
            "The following configurations assign held-out samples using **nearest training "
            f"medoids** (`uses_nearest_medoid_assignment=True`): `{', '.join(flagged)}`. "
            "Within-feature-space distances for those configurations favor the training medoids "
            "by construction; use the independent view(s) and the common nearest-representative "
            "baseline comparison to judge them fairly."
        )
        lines.append("")

    lines.append("## 3. Held-Out Representativeness Summary (Validation Split)")
    lines.append("")
    summary_cols = [
        "config_name",
        "model_name",
        "view_name",
        "is_independent_view",
        "n_representatives",
        "train_assigned_fraction",
        "eval_assigned_fraction",
        "assigned_sample_weighted_median",
        "assigned_sample_weighted_p90",
        "assigned_cluster_avg_median",
        "nearest_rep_sample_weighted_mean",
        "baseline_random_per_cluster_nearest_mean",
        "baseline_global_random_nearest_mean",
        "gain_nearest_vs_global_random_pct",
    ]
    present_cols = [c for c in summary_cols if c in summary_df.columns]
    lines.append(_df_to_markdown_table(summary_df[present_cols]))
    lines.append("")

    if not matched_k_df.empty:
        lines.append("## 4. Matched Representative-Count (`k`) Comparisons")
        lines.append("")
        mk_cols = [
            "view_name",
            "n_representatives",
            "rank_nearest_rep_at_k",
            "config_name",
            "model_name",
            "nearest_rep_sample_weighted_mean",
            "assigned_sample_weighted_mean",
            "assigned_cluster_avg_mean",
            "baseline_global_random_nearest_mean",
            "gain_nearest_vs_global_random_pct",
        ]
        lines.append(
            _df_to_markdown_table(
                matched_k_df[[c for c in mk_cols if c in matched_k_df.columns]]
            )
        )
        lines.append("")

    if selected_configs:
        lines.append("## 5. Per-Cluster Diagnostics (Where Representation Succeeds or Fails)")
        lines.append("")
        diag_cols = [
            "config_name",
            "view_name",
            "cluster_id",
            "representative_id",
            "train_size",
            "eval_size",
            "status",
            "median_distance",
            "p90_distance",
            "mean_distance",
        ]
        sub_pc = per_cluster_df[per_cluster_df["config_name"].isin(selected_configs)].copy()
        sub_pc = sub_pc.sort_values(
            ["config_name", "view_name", "p90_distance"], ascending=[True, True, False]
        )
        lines.append(
            _df_to_markdown_table(
                sub_pc[[c for c in diag_cols if c in sub_pc.columns]]
            )
        )
        lines.append("")

    if holdout_df is not None and not holdout_df.empty:
        lines.append("## 6. Locked Final Holdout Verification (10% `predict` Split)")
        lines.append("")
        lines.append(
            "Configurations below were selected strictly on the 70%/20% development split using "
            "`within_feature_space` scores only (independent views were never used during "
            "selection), then evaluated once on the untouched 10% holdout split."
        )
        lines.append("")
        lines.append(_df_to_markdown_table(holdout_df[present_cols]))
        lines.append("")

    report_path = output_dir / "representativeness_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_tight_vs_dispersed_fixture(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR / "fixture_verification",
    n_baseline_repeats: int = 20,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run a deterministic verification fixture contrasting tight vs. merged/dispersed clusters.

    Constructs 5 tight true sub-groups in 4D clustering space plus a correlated 2D
    independent evaluation view (never used during clustering or medoid selection).
    Compares:
      - ``fixture_merged_4clusters``: 3 tight clusters (C0, C1, C2) + 1 deliberately
        merged/dispersed cluster (C3 combining two distant sub-groups), vs.
      - ``fixture_clean_5clusters``: all 5 tight clusters separated cleanly.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 5 tight underlying sub-groups in 4D clustering space and 2D independent measurement space.
    cluster_centers = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 0.0],
            [6.0, 6.0, 0.0, 0.0],
            [6.0, 6.0, 6.0, 6.0],  # merged with group 3 in the broken 4-cluster partition!
        ],
        dtype=float,
    )
    independent_centers = np.array(
        [
            [0.0, 0.0],
            [5.0, 0.0],
            [0.0, 5.0],
            [5.0, 5.0],
            [12.0, 12.0],  # distinctly separated in the independent view too!
        ],
        dtype=float,
    )

    n_per_train = 60
    n_per_eval = 30
    X_tr_blocks, X_ev_blocks = [], []
    Y_tr_blocks, Y_ev_blocks = [], []
    true_tr, true_ev = [], []

    for gid in range(5):
        X_tr_blocks.append(cluster_centers[gid] + rng.normal(0.0, 0.15, size=(n_per_train, 4)))
        X_ev_blocks.append(cluster_centers[gid] + rng.normal(0.0, 0.15, size=(n_per_eval, 4)))
        Y_tr_blocks.append(independent_centers[gid] + rng.normal(0.0, 0.20, size=(n_per_train, 2)))
        Y_ev_blocks.append(independent_centers[gid] + rng.normal(0.0, 0.20, size=(n_per_eval, 2)))
        true_tr.append(np.full(n_per_train, gid, dtype=int))
        true_ev.append(np.full(n_per_eval, gid, dtype=int))

    X_train = np.vstack(X_tr_blocks)
    X_eval = np.vstack(X_ev_blocks)
    Y_train = np.vstack(Y_tr_blocks)
    Y_eval = np.vstack(Y_ev_blocks)
    y_tr_clean = np.concatenate(true_tr)
    y_ev_clean = np.concatenate(true_ev)

    # Deliberately merge sub-groups 3 and 4 into a single dispersed cluster (label 3).
    y_tr_merged = np.where(y_tr_clean == 4, 3, y_tr_clean)
    y_ev_merged = np.where(y_ev_clean == 4, 3, y_ev_clean)

    ind_view = EvaluationView(
        name="independent_external_signal",
        is_independent=True,
        description=(
            "Independent 2D external measurement excluded from clustering and medoid selection "
            "(Euclidean distance)."
        ),
        metric="euclidean",
        X_train=Y_train,
        X_eval=Y_eval,
        feature_names=("external_dim_1", "external_dim_2"),
    )

    # Fit K-Means(k=4) and K-Means(k=5) alongside the explicit merged partition.
    sample_ids = [f"tr_{i:03d}" for i in range(len(X_train))]

    res_merged = evaluate_representativeness(
        X_train_cluster=X_train,
        X_eval_cluster=X_eval,
        train_labels=y_tr_merged,
        eval_labels=y_ev_merged,
        cluster_metric="euclidean",
        sample_ids_train=sample_ids,
        independent_views=[ind_view],
        assignment_rule="fixture_merged_partition (C3 merges two distant sub-groups)",
        uses_nearest_medoid_assignment=False,
        n_baseline_repeats=n_baseline_repeats,
        seed=seed,
        config_name="fixture_merged_k4",
        model_name="Merged-Partition",
        split_name="fixture_holdout",
    )

    km4 = KMeans(n_clusters=4, random_state=seed, n_init=10)
    res_km4 = evaluate_representativeness(
        X_train_cluster=X_train,
        X_eval_cluster=X_eval,
        train_labels=km4.fit_predict(X_train),
        eval_labels=km4.predict(X_eval),
        cluster_metric="euclidean",
        sample_ids_train=sample_ids,
        independent_views=[ind_view],
        assignment_rule="native_predict (KMeans nearest centroid)",
        uses_nearest_medoid_assignment=False,
        n_baseline_repeats=n_baseline_repeats,
        seed=seed,
        config_name="fixture_kmeans_k4",
        model_name="K-Means",
        split_name="fixture_holdout",
    )

    km5 = KMeans(n_clusters=5, random_state=seed, n_init=10)
    res_km5 = evaluate_representativeness(
        X_train_cluster=X_train,
        X_eval_cluster=X_eval,
        train_labels=km5.fit_predict(X_train),
        eval_labels=km5.predict(X_eval),
        cluster_metric="euclidean",
        sample_ids_train=sample_ids,
        independent_views=[ind_view],
        assignment_rule="native_predict (KMeans nearest centroid)",
        uses_nearest_medoid_assignment=False,
        n_baseline_repeats=n_baseline_repeats,
        seed=seed,
        config_name="fixture_kmeans_k5",
        model_name="K-Means",
        split_name="fixture_holdout",
    )

    results = [res_merged, res_km4, res_km5]
    summary_df = pd.concat([r.summary_df for r in results], ignore_index=True)
    baseline_df = pd.concat([r.baseline_df for r in results], ignore_index=True)
    per_cluster_df = pd.concat([r.per_cluster_df for r in results], ignore_index=True)
    matched_k_df = build_matched_k_comparison(summary_df)

    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    baseline_df.to_csv(output_dir / "baseline_comparison.csv", index=False)
    per_cluster_df.to_csv(output_dir / "per_cluster_diagnostics.csv", index=False)
    matched_k_df.to_csv(output_dir / "matched_k_comparison.csv", index=False)

    fig_dir = output_dir / "figures"
    _plot_distance_vs_k(summary_df, fig_dir / "distance_vs_k.png")
    _plot_baseline_comparison(baseline_df, "fixture_merged_k4", fig_dir / "baseline_comparison.png")
    _plot_per_cluster_diagnostics(
        per_cluster_df, "fixture_merged_k4", fig_dir / "per_cluster_diagnostics.png"
    )

    view_descriptions = {
        "within_feature_space": (
            False,
            "4D synthetic clustering space (Euclidean distance).",
        ),
        "independent_external_signal": (True, ind_view.description),
    }
    report_path = write_representativeness_report(
        output_dir=output_dir,
        title="Tight vs. Merged/Dispersed Cluster Representativeness Fixture",
        summary_df=summary_df,
        matched_k_df=matched_k_df,
        per_cluster_df=per_cluster_df,
        holdout_df=None,
        view_descriptions=view_descriptions,
        selected_configs=["fixture_merged_k4", "fixture_kmeans_k5"],
        selection_note=(
            "Verification fixture: C0, C1, C2 are tight clusters; C3 deliberately merges two "
            "distant sub-groups. The independent 2D signal is never used for clustering or "
            "medoid selection."
        ),
    )

    return {
        "output_dir": output_dir,
        "report_path": report_path,
        "summary_df": summary_df,
        "baseline_df": baseline_df,
        "per_cluster_df": per_cluster_df,
        "matched_k_df": matched_k_df,
    }


def run_phase1_representativeness(
    *,
    data_path: Path = DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    models: tuple[str, ...] = AVAILABLE_MODELS,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    hdbscan_fracs: tuple[float, ...] = DEFAULT_HDBSCAN_FRACS,
    spearman_thresholds: tuple[float, ...] = THRESHOLDS,
    use_adr: bool = USE_ADR,
    use_log: bool = USE_LOG,
    cat_mode: str = CAT_MODE,
    n_baseline_repeats: int = 15,
    agg_sample_size: int = N_SAMPLE,
    hdbscan_sample_size: int = 3000,
    spearman_sample_size: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run full Phase 1 representativeness evaluation across models and representative counts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, (df_train, df_val, df_predict), feature_groups = load_phase1_data(
        data_path, use_adr=use_adr, use_log=use_log, cat_mode=cat_mode
    )
    features = feature_groups.all_features

    # Strictly fit preprocessing on 70% training split only.
    preprocessor = build_preprocessor(feature_groups)
    X_train = as_dense_float(preprocessor.fit_transform(df_train[features]))
    X_val = as_dense_float(preprocessor.transform(df_val[features]))
    X_holdout = as_dense_float(preprocessor.transform(df_predict[features]))
    sample_ids_train = df_train.index.to_list()

    # Build leakage-free independent evaluation views strictly fitted on df_train.
    val_independent_views = build_phase1_independent_views(
        df_train, df_val, clustering_features=features
    )
    holdout_independent_views = build_phase1_independent_views(
        df_train, df_predict, clustering_features=features
    )

    # Build grid of configurations across models & varying representative counts.
    grid: list[tuple[str, dict[str, Any]]] = []
    for family in models:
        if family in ("kmeans", "gmm", "emeans"):
            for k in k_values:
                grid.append((family, {"k": int(k)}))
        elif family == "agglomerative":
            for k in k_values:
                grid.append((family, {"k": int(k), "linkage": "ward", "metric": "euclidean"}))
        elif family == "hdbscan":
            for frac in hdbscan_fracs:
                grid.append((family, {"min_cluster_size_frac": float(frac), "min_samples": 15}))
        elif family == "spearman":
            for theta in spearman_thresholds:
                grid.append((family, {"theta": float(theta)}))
        else:
            raise ValueError(f"Unknown model family {family!r}. Choose from {AVAILABLE_MODELS}.")

    val_results: list[RepresentativenessResult] = []
    config_lookup: dict[str, tuple[str, dict[str, Any]]] = {}
    for family, params in grid:
        res = _fit_and_evaluate_config(
            model_family=family,
            params=params,
            X_train=X_train,
            X_eval=X_val,
            sample_ids_train=sample_ids_train,
            independent_views=val_independent_views,
            split_name="validation_20pct",
            n_baseline_repeats=n_baseline_repeats,
            seed=seed,
            agg_sample_size=agg_sample_size,
            hdbscan_sample_size=hdbscan_sample_size,
            spearman_sample_size=spearman_sample_size,
        )
        val_results.append(res)
        cfg_name = str(res.metadata["config_name"])
        config_lookup[cfg_name] = (family, params)

    summary_df = pd.concat([r.summary_df for r in val_results], ignore_index=True)
    baseline_df = pd.concat([r.baseline_df for r in val_results], ignore_index=True)
    per_cluster_df = pd.concat([r.per_cluster_df for r in val_results], ignore_index=True)
    matched_k_df = build_matched_k_comparison(summary_df)

    # Select one configuration per model family STRICTLY via within_feature_space gain
    # over matched-k global random (never using independent views during selection!).
    within_val = summary_df[summary_df["view_name"] == "within_feature_space"].copy()
    selected_configs: list[str] = []
    for _, grp in within_val.groupby("model_name", sort=True):
        valid_grp = grp.dropna(subset=["gain_nearest_vs_global_random_pct"])
        if not valid_grp.empty:
            best_row = valid_grp.sort_values(
                "gain_nearest_vs_global_random_pct", ascending=False
            ).iloc[0]
            selected_configs.append(str(best_row["config_name"]))

    # Evaluate selected configurations ONCE on the locked 10% holdout split (`df_predict`).
    holdout_results: list[RepresentativenessResult] = []
    for cfg_name in selected_configs:
        family, params = config_lookup[cfg_name]
        h_res = _fit_and_evaluate_config(
            model_family=family,
            params=params,
            X_train=X_train,
            X_eval=X_holdout,
            sample_ids_train=sample_ids_train,
            independent_views=holdout_independent_views,
            split_name="holdout_10pct",
            n_baseline_repeats=n_baseline_repeats,
            seed=seed,
            agg_sample_size=agg_sample_size,
            hdbscan_sample_size=hdbscan_sample_size,
            spearman_sample_size=spearman_sample_size,
        )
        holdout_results.append(h_res)

    holdout_summary_df = (
        pd.concat([r.summary_df for r in holdout_results], ignore_index=True)
        if holdout_results
        else pd.DataFrame()
    )
    holdout_per_cluster_df = (
        pd.concat([r.per_cluster_df for r in holdout_results], ignore_index=True)
        if holdout_results
        else pd.DataFrame()
    )

    # Persist structured tables.
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    summary_df[
        [
            "config_name",
            "model_name",
            "view_name",
            "is_independent_view",
            "n_representatives",
            "train_assigned_fraction",
            "eval_assigned_fraction",
            "assigned_sample_weighted_mean",
            "assigned_sample_weighted_median",
            "assigned_sample_weighted_p90",
            "assigned_cluster_avg_mean",
            "nearest_rep_sample_weighted_mean",
            "baseline_random_per_cluster_nearest_mean",
            "baseline_global_random_nearest_mean",
            "baseline_global_ff_nearest_mean",
            "gain_nearest_vs_global_random_pct",
        ]
    ].to_csv(output_dir / "distance_vs_k.csv", index=False)
    baseline_df.to_csv(output_dir / "baseline_comparison.csv", index=False)
    per_cluster_df.to_csv(output_dir / "per_cluster_diagnostics.csv", index=False)
    matched_k_df.to_csv(output_dir / "matched_k_comparison.csv", index=False)
    if not holdout_summary_df.empty:
        holdout_summary_df.to_csv(output_dir / "holdout_final_evaluation.csv", index=False)
        holdout_per_cluster_df.to_csv(
            output_dir / "holdout_per_cluster_diagnostics.csv", index=False
        )

    # Primary configuration for visual plots (best non-medoid-biased within-space gain).
    plot_cfg = selected_configs[0] if selected_configs else str(summary_df.iloc[0]["config_name"])
    non_medoid_within = within_val[within_val["uses_nearest_medoid_assignment"] == False]  # noqa: E712
    if not non_medoid_within.empty:
        valid_nm = non_medoid_within.dropna(subset=["gain_nearest_vs_global_random_pct"])
        if not valid_nm.empty:
            plot_cfg = str(
                valid_nm.sort_values(
                    "gain_nearest_vs_global_random_pct", ascending=False
                ).iloc[0]["config_name"]
            )

    fig_dir = output_dir / "figures"
    _plot_distance_vs_k(summary_df, fig_dir / "distance_vs_k.png")
    _plot_baseline_comparison(baseline_df, plot_cfg, fig_dir / "baseline_comparison.png")
    _plot_per_cluster_diagnostics(
        per_cluster_df, plot_cfg, fig_dir / "per_cluster_diagnostics.png"
    )

    view_descriptions: dict[str, tuple[bool, str]] = {
        "within_feature_space": (
            False,
            f"Within-feature-space representativeness over clustering features {features}.",
        )
    }
    for v in val_independent_views:
        view_descriptions[v.name] = (True, v.description)

    report_path = write_representativeness_report(
        output_dir=output_dir,
        title="Cluster Representativeness Evaluation Report (City Hotel H2)",
        summary_df=summary_df,
        matched_k_df=matched_k_df,
        per_cluster_df=per_cluster_df,
        holdout_df=holdout_summary_df,
        view_descriptions=view_descriptions,
        selected_configs=selected_configs,
        selection_note=(
            "Leakage control: preprocessing, clustering, and medoid selection fit strictly on the "
            "70% training split. Per-model selection for locked 10% holdout verification uses "
            "`within_feature_space` only; independent evaluation views are strictly excluded from "
            "clustering, medoid selection, and model selection."
        ),
    )

    return {
        "output_dir": output_dir,
        "report_path": report_path,
        "summary_df": summary_df,
        "baseline_df": baseline_df,
        "per_cluster_df": per_cluster_df,
        "matched_k_df": matched_k_df,
        "holdout_summary_df": holdout_summary_df,
        "selected_configs": selected_configs,
    }


def add_representativeness_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register CLI arguments shared by main.py and run_representativeness.py."""
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH,
        help=f"Path to cleaned Phase 1 CSV (default: {DATA_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for tables, charts, and report (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=AVAILABLE_MODELS,
        default=list(AVAILABLE_MODELS),
        help="Clustering model families to evaluate.",
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=list(DEFAULT_K_VALUES),
        help="Cluster counts k for fixed-k models (default: 3 4 5 6 8).",
    )
    parser.add_argument(
        "--baseline-repeats",
        type=int,
        default=15,
        help="Number of seeded random baseline draws per configuration (default: 15).",
    )
    parser.add_argument(
        "--use-adr",
        action=argparse.BooleanOptionalAction,
        default=USE_ADR,
        help="Include ADR in clustering features (automatically drops ADR from independent view).",
    )
    parser.add_argument(
        "--cat-mode",
        choices=("none", "reduced", "all"),
        default=CAT_MODE,
        help=f"Categorical feature mode for clustering (default: {CAT_MODE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed (default: {SEED}).",
    )
    parser.add_argument(
        "--verify-fixture",
        action="store_true",
        help="Run the small tight-vs-merged/dispersed verification fixture instead of H2 CSV.",
    )
    return parser


def run_from_args(args: argparse.Namespace) -> int:
    """Execute representativeness evaluation from parsed CLI arguments."""
    if args.verify_fixture:
        out_dir = (
            args.output_dir
            if args.output_dir != DEFAULT_OUTPUT_DIR
            else DEFAULT_OUTPUT_DIR / "fixture_verification"
        )
        res = run_tight_vs_dispersed_fixture(
            output_dir=out_dir,
            n_baseline_repeats=args.baseline_repeats,
            seed=args.seed,
        )
        print("Fixture verification completed.")
        print("Report:", res["report_path"].resolve())
        pc = res["per_cluster_df"]
        merged_pc = pc[pc["config_name"] == "fixture_merged_k4"][
            [
                "view_name",
                "cluster_id",
                "representative_id",
                "train_size",
                "eval_size",
                "median_distance",
                "p90_distance",
            ]
        ]
        print("\nPer-cluster diagnostics (fixture_merged_k4 — C3 deliberately merges 2 groups):")
        print(merged_pc.to_string(index=False))
        return 0

    if not args.data.is_file():
        print(f"Dataset not found: {args.data}. Run preprocessing or pass --verify-fixture.")
        return 2

    res = run_phase1_representativeness(
        data_path=args.data,
        output_dir=args.output_dir,
        models=tuple(args.models),
        k_values=tuple(args.k_values),
        use_adr=args.use_adr,
        cat_mode=args.cat_mode,
        n_baseline_repeats=args.baseline_repeats,
        seed=args.seed,
    )
    print("Cluster representativeness evaluation completed.")
    print("Report:", res["report_path"].resolve())
    print("Outputs:", res["output_dir"].resolve())
    print("\nLocked 10% holdout summary (selected via within_feature_space only):")
    holdout_df = res["holdout_summary_df"]
    if not holdout_df.empty:
        cols = [
            "config_name",
            "view_name",
            "is_independent_view",
            "n_representatives",
            "eval_assigned_fraction",
            "assigned_sample_weighted_median",
            "assigned_sample_weighted_p90",
            "nearest_rep_sample_weighted_mean",
            "baseline_global_random_nearest_mean",
            "gain_nearest_vs_global_random_pct",
        ]
        print(holdout_df[cols].round(4).to_string(index=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Nezar-inspired cluster representativeness evaluation."
    )
    add_representativeness_arguments(parser)
    args = parser.parse_args()
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
