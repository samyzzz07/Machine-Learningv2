"""Unified Decision Tree surrogate profiling & validation for clustering models.

Fits a shallow, interpretable DecisionTreeClassifier strictly on the 70% training split
to predict each clustering model's cluster assignments from unscaled, human-readable
booking features, then evaluates surrogate fidelity on the 20% validation split.

Architecture:
  - Unified validation engine (`run_decision_tree_profiling`) shared across all models:
    depth sweep, fidelity & agreement metrics (Accuracy, Macro-F1, Balanced Accuracy,
    ARI, AMI), per-cluster recoverability, Gini + validation permutation feature
    importances, IF-THEN leaf rule extraction with post-hoc ADR/CancelRate stats,
    publication-ready charts, and Markdown reports.
  - Thin per-model loader adapters (`MODEL_REGISTRY` / `load_model_predictions`) that
    load saved `.pkl` artifacts WITHOUT retraining.
  - Per-model output folders under `outputs/decision_tree_profiling/<model>/` plus a
    unified cross-model comparison table, chart, and report.

Leakage Control:
  - Post-hoc outcomes (`ADR`, `IsCanceled`) are strictly excluded from tree inputs and
    attached only post-hoc to leaf summaries.
  - Surrogate trees are fitted on `df_train` (70%) and scored on `df_val` (20%); the
    10% holdout split is never touched.

Usage:
    # Profile all 6 main Optuna-tuned clustering models (default):
    python src/hotel_booking/clustering/profile_decision_trees.py

    # Profile specific models:
    python src/hotel_booking/clustering/profile_decision_trees.py --models kmeans gmm emeans

    # Profile main + 2D PCA variants:
    python src/hotel_booking/clustering/profile_decision_trees.py --models all

    # Use extended pre-arrival behavioral features instead of model-only features:
    python src/hotel_booking/clustering/profile_decision_trees.py --feature-mode extended
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import COL_ADR, COL_CANCEL, DATA_PATH, SEED
from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    engineer_features,
    load_phase1_data,
)
from hotel_booking.clustering.preprocessing.hdbscan_preprocessing import (
    engineer_hdbscan_continuous_features,
)

CLUSTERING_DIR = Path(__file__).resolve().parent
OUTPUTS_BASE = CLUSTERING_DIR / "outputs"
DEFAULT_OUTPUT_DIR = OUTPUTS_BASE / "decision_tree_profiling"

POSTHOC_FORBIDDEN_COLS = frozenset(
    {
        COL_ADR,
        "ADR",
        "ADR_clipped",
        COL_CANCEL,
        "IsCanceled",
        "EstimatedRevenue",
        "ReservationStatus",
        "ReservationStatusDate",
    }
)

EXTENDED_PREARRIVAL_FEATURES = [
    "LeadTime",
    "TotalNights",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "HasWeekend",
    "HasSpecialReq",
    "TotalOfSpecialRequests",
    "TotalGuests",
    "IsRepeatedGuest",
    "HasPreviousCancellation",
    "MarketSegment",
    "Meal",
    "ReservedRoomType",
    "CustomerType",
    "DistributionChannel",
]

DEFAULT_DEPTH_SWEEP = (2, 3, 4, 5, 6)


@dataclass(frozen=True)
class ModelSpec:
    """Thin registry metadata for a saved clustering artifact."""

    key: str
    display_name: str
    model_path: Path
    group: str  # "main" or "2d"
    needs_continuous_features: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "kmeans": ModelSpec(
        key="kmeans",
        display_name="K-Means (Optuna 4D)",
        model_path=OUTPUTS_BASE / "kmeans_optuna" / "kmeans_optuna_model.pkl",
        group="main",
    ),
    "agglomerative": ModelSpec(
        key="agglomerative",
        display_name="Agglomerative (Optuna 4D)",
        model_path=OUTPUTS_BASE / "agglomerative_optuna" / "agglomerative_optuna_model.pkl",
        group="main",
    ),
    "gmm": ModelSpec(
        key="gmm",
        display_name="GMM (Optuna 4D)",
        model_path=OUTPUTS_BASE / "gmm_optuna" / "gmm_optuna_model.pkl",
        group="main",
    ),
    "hdbscan_trial_a": ModelSpec(
        key="hdbscan_trial_a",
        display_name="HDBSCAN (Optuna 4D)",
        model_path=OUTPUTS_BASE / "hdbscan_optuna" / "hdbscan_optuna_model.pkl",
        group="main",
    ),
    "hdbscan_continuous": ModelSpec(
        key="hdbscan_continuous",
        display_name="HDBSCAN (Continuous FAMD)",
        model_path=OUTPUTS_BASE / "hdbscan_continuous" / "hdbscan_continuous_optuna_model.pkl",
        group="main",
        needs_continuous_features=True,
    ),
    "emeans": ModelSpec(
        key="emeans",
        display_name="E-Means (Optuna 4D)",
        model_path=OUTPUTS_BASE / "emeans_optuna" / "emeans_optuna_model.pkl",
        group="main",
    ),
    "kmeans_2d": ModelSpec(
        key="kmeans_2d",
        display_name="K-Means (2D PCA)",
        model_path=OUTPUTS_BASE / "kmeans_profiling_2d" / "kmeans_2d_model.pkl",
        group="2d",
    ),
    "agglomerative_2d": ModelSpec(
        key="agglomerative_2d",
        display_name="Agglomerative (2D PCA)",
        model_path=OUTPUTS_BASE / "agglomerative_profiling_2d" / "agglomerative_2d_model.pkl",
        group="2d",
    ),
    "gmm_2d": ModelSpec(
        key="gmm_2d",
        display_name="GMM (2D PCA)",
        model_path=OUTPUTS_BASE / "gmm_profiling_2d" / "gmm_2d_model.pkl",
        group="2d",
    ),
    "hdbscan_2d": ModelSpec(
        key="hdbscan_2d",
        display_name="HDBSCAN (2D PCA)",
        model_path=OUTPUTS_BASE / "hdbscan_profiling_2d" / "hdbscan_2d_model.pkl",
        group="2d",
    ),
    "emeans_2d": ModelSpec(
        key="emeans_2d",
        display_name="E-Means (2D PCA)",
        model_path=OUTPUTS_BASE / "emeans_profiling_2d" / "emeans_2d_model.pkl",
        group="2d",
    ),
}


@dataclass
class LoadedClusterPredictions:
    """Standardized output of any thin per-model loader adapter."""

    key: str
    display_name: str
    model_path: Path
    df_train: pd.DataFrame
    df_val: pd.DataFrame
    train_labels: np.ndarray
    val_labels: np.ndarray
    model_feature_names: list[str]
    feature_space: str


def _infer_pipeline_used_features(pipeline: Pipeline, fallback: list[str]) -> list[str]:
    """Infer the active (non-dropped) input features actually transformed by a Pipeline."""
    pre = pipeline.named_steps.get("preprocessor")
    if pre is not None and hasattr(pre, "transformers_"):
        cols: list[str] = []
        for name, trans, col_spec in pre.transformers_:
            if trans == "drop" or name == "remainder":
                continue
            if isinstance(col_spec, (list, tuple, np.ndarray)):
                cols.extend(str(c) for c in col_spec)
            elif isinstance(col_spec, str):
                cols.append(col_spec)
        if cols:
            return list(dict.fromkeys(cols))
    if pre is not None and hasattr(pre, "feature_names_in_"):
        return [str(c) for c in pre.feature_names_in_]
    return list(fallback)


def _predict_with_pipeline(
    pipeline: Pipeline, df: pd.DataFrame, feature_names: list[str]
) -> np.ndarray:
    """Call pipeline.predict with the exact columns its preprocessor expects."""
    pre = pipeline.named_steps.get("preprocessor")
    if pre is not None and hasattr(pre, "feature_names_in_"):
        req_cols = [str(c) for c in pre.feature_names_in_]
        if all(c in df.columns for c in req_cols):
            return np.asarray(pipeline.predict(df[req_cols]), dtype=int)
    return np.asarray(pipeline.predict(df[feature_names]), dtype=int)


def load_model_predictions(
    spec: ModelSpec,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    fallback_features: list[str],
) -> LoadedClusterPredictions:
    """Thin per-model adapter: load saved `.pkl` without retraining and predict train/val labels."""
    if not spec.model_path.exists():
        raise FileNotFoundError(f"Saved model artifact not found: {spec.model_path}")

    saved = joblib.load(spec.model_path)

    tr_df = (
        engineer_hdbscan_continuous_features(df_train)
        if spec.needs_continuous_features
        else df_train
    )
    va_df = (
        engineer_hdbscan_continuous_features(df_val) if spec.needs_continuous_features else df_val
    )

    if isinstance(saved, Pipeline):
        pipeline = saved
        feature_names = _infer_pipeline_used_features(pipeline, fallback_features)
        feature_space = (
            "2D_PCA" if "pca" in pipeline.named_steps else f"{len(feature_names)}D_Trial_A"
        )
        train_labels = _predict_with_pipeline(pipeline, tr_df, feature_names)
        val_labels = _predict_with_pipeline(pipeline, va_df, feature_names)
    elif isinstance(saved, dict) and "pipeline" in saved:
        pipeline = saved["pipeline"]
        feature_names = list(
            saved.get("feature_names") or _infer_pipeline_used_features(pipeline, fallback_features)
        )
        if any(col not in tr_df.columns for col in feature_names):
            use_adr = bool(saved.get("use_adr", False))
            adr_cap = saved.get("adr_cap")
            tr_df = engineer_features(tr_df, use_adr=use_adr, adr_cap=adr_cap)
            va_df = engineer_features(va_df, use_adr=use_adr, adr_cap=adr_cap)

        if spec.needs_continuous_features:
            feature_space = "Continuous_FAMD"
        elif "pca" in pipeline.named_steps:
            feature_space = "2D_PCA"
        else:
            feature_space = f"{len(feature_names)}D_Trial_A"

        train_labels = _predict_with_pipeline(pipeline, tr_df, feature_names)
        val_labels = _predict_with_pipeline(pipeline, va_df, feature_names)
    elif isinstance(saved, dict) and "model" in saved and "preprocessor" in saved:
        preprocessor = saved["preprocessor"]
        pca_model = saved.get("pca_model")
        model = saved["model"]
        feature_names = list(saved.get("feature_names") or fallback_features)
        X_tr = as_dense_float(preprocessor.transform(tr_df[feature_names]))
        X_va = as_dense_float(preprocessor.transform(va_df[feature_names]))
        if pca_model is not None:
            X_tr = as_dense_float(pca_model.transform(X_tr))
            X_va = as_dense_float(pca_model.transform(X_va))
            feature_space = "PCA"
        else:
            feature_space = f"{len(feature_names)}D_Raw"
        train_labels = np.asarray(model.predict(X_tr), dtype=int)
        val_labels = np.asarray(model.predict(X_va), dtype=int)
    else:
        raise ValueError(
            f"Unsupported artifact format for {spec.key} at {spec.model_path}: {type(saved).__name__}"
        )

    return LoadedClusterPredictions(
        key=spec.key,
        display_name=spec.display_name,
        model_path=spec.model_path,
        df_train=tr_df.reset_index(drop=True),
        df_val=va_df.reset_index(drop=True),
        train_labels=train_labels,
        val_labels=val_labels,
        model_feature_names=feature_names,
        feature_space=feature_space,
    )


def _prepare_tree_features(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    candidate_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Build unscaled, human-readable feature matrices strictly fitted on train.

    Numeric columns stay in original units (train-median imputed if any NaN exists).
    Categorical columns are one-hot encoded with readable `Col=Category` labels.
    Post-hoc target columns (`ADR`, `IsCanceled`) are strictly excluded.
    """
    safe_cols = [
        c
        for c in dict.fromkeys(candidate_cols)
        if c not in POSTHOC_FORBIDDEN_COLS and c in df_train.columns and c in df_val.columns
    ]
    if not safe_cols:
        raise ValueError(f"No valid leakage-free feature columns found from {candidate_cols}")

    numeric_cols = [c for c in safe_cols if pd.api.types.is_numeric_dtype(df_train[c])]
    cat_cols = [c for c in safe_cols if c not in numeric_cols]

    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    encoded_names: list[str] = []

    if numeric_cols:
        tr_num = df_train[numeric_cols].apply(pd.to_numeric, errors="coerce")
        va_num = df_val[numeric_cols].apply(pd.to_numeric, errors="coerce")
        medians = tr_num.median(axis=0).fillna(0.0)
        tr_num = tr_num.fillna(medians)
        va_num = va_num.fillna(medians)
        train_parts.append(tr_num.to_numpy(dtype=float))
        val_parts.append(va_num.to_numpy(dtype=float))
        encoded_names.extend(numeric_cols)

    if cat_cols:
        tr_cat = df_train[cat_cols].fillna("Missing").astype(str)
        va_cat = df_val[cat_cols].fillna("Missing").astype(str)
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        tr_ohe = ohe.fit_transform(tr_cat)
        va_ohe = ohe.transform(va_cat)
        train_parts.append(np.asarray(tr_ohe, dtype=float))
        val_parts.append(np.asarray(va_ohe, dtype=float))
        for col, cats in zip(cat_cols, ohe.categories_):
            for cat in cats:
                encoded_names.append(f"{col}={cat}")

    X_train_dt = np.hstack(train_parts)
    X_val_dt = np.hstack(val_parts)
    return X_train_dt, X_val_dt, encoded_names, safe_cols


def _cluster_label_str(cid: int) -> str:
    return "Noise (-1)" if int(cid) == -1 else f"C{int(cid)}"


def _compute_leaf_purity(
    tree_clf: DecisionTreeClassifier,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> float:
    """Weighted validation purity across populated leaves (in percent)."""
    leaf_ids = tree_clf.apply(X_val)
    preds = tree_clf.predict(X_val)
    total = len(y_val)
    if total == 0:
        return 0.0
    correct = 0
    for lid in np.unique(leaf_ids):
        mask = leaf_ids == lid
        # Purity of the leaf with respect to the tree's predicted class at that leaf
        correct += int(np.sum(y_val[mask] == preds[mask]))
    return 100.0 * correct / total


def _extract_leaf_rules_table(
    tree_clf: DecisionTreeClassifier,
    feature_names: list[str],
    X_val: np.ndarray,
    y_val: np.ndarray,
    df_val: pd.DataFrame,
) -> pd.DataFrame:
    """Extract clean IF-THEN rules for every leaf with validation purity & post-hoc business metrics."""
    tree = tree_clf.tree_
    leaf_paths: dict[int, list[str]] = {}

    def _recurse(node_id: int, conditions: list[str]) -> None:
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        if left == right:  # leaf node
            leaf_paths[node_id] = list(conditions)
            return
        fname = feature_names[int(tree.feature[node_id])]
        thresh = float(tree.threshold[node_id])
        # Make binary indicators and OHE columns super readable
        if "=" in fname and abs(thresh - 0.5) < 1e-6:
            left_cond = f"NOT ({fname})"
            right_cond = f"{fname}"
        elif fname.startswith("Has") and abs(thresh - 0.5) < 1e-6:
            left_cond = f"{fname} == 0"
            right_cond = f"{fname} == 1"
        else:
            left_cond = f"{fname} <= {thresh:.2f}"
            right_cond = f"{fname} > {thresh:.2f}"
        _recurse(left, conditions + [left_cond])
        _recurse(right, conditions + [right_cond])

    _recurse(0, [])

    val_leaf_ids = tree_clf.apply(X_val)
    classes = tree_clf.classes_
    total_val = len(y_val)
    rows: list[dict[str, Any]] = []

    for leaf_id, conds in sorted(leaf_paths.items()):
        mask = val_leaf_ids == leaf_id
        n_val = int(mask.sum())
        pred_class = int(classes[int(np.argmax(tree.value[leaf_id][0]))])
        train_n = int(tree.n_node_samples[leaf_id])
        train_counts = tree.value[leaf_id][0]
        train_purity = (
            100.0 * float(np.max(train_counts)) / float(np.sum(train_counts))
            if np.sum(train_counts) > 0
            else 0.0
        )

        if n_val > 0:
            val_sub_y = y_val[mask]
            val_purity = 100.0 * float(np.mean(val_sub_y == pred_class))
            sub_df = df_val.iloc[np.where(mask)[0]]
            adr_mean = float(sub_df[COL_ADR].mean()) if COL_ADR in sub_df.columns else np.nan
            adr_median = float(sub_df[COL_ADR].median()) if COL_ADR in sub_df.columns else np.nan
            cancel_pct = (
                100.0 * float(sub_df[COL_CANCEL].mean()) if COL_CANCEL in sub_df.columns else np.nan
            )
            est_rev = (
                float((sub_df[COL_ADR] * sub_df["TotalNights"]).mean())
                if COL_ADR in sub_df.columns and "TotalNights" in sub_df.columns
                else np.nan
            )
        else:
            val_purity = np.nan
            adr_mean = np.nan
            adr_median = np.nan
            cancel_pct = np.nan
            est_rev = np.nan

        rows.append(
            {
                "leaf_id": int(leaf_id),
                "predicted_cluster": pred_class,
                "predicted_label": _cluster_label_str(pred_class),
                "train_n": train_n,
                "train_purity_pct": round(train_purity, 2),
                "val_n": n_val,
                "val_share_pct": round(100.0 * n_val / total_val, 2) if total_val else 0.0,
                "val_purity_pct": round(val_purity, 2) if np.isfinite(val_purity) else np.nan,
                "ADR_mean_posthoc": round(adr_mean, 2) if np.isfinite(adr_mean) else np.nan,
                "ADR_median_posthoc": round(adr_median, 2) if np.isfinite(adr_median) else np.nan,
                "EstRevenue_mean_posthoc": round(est_rev, 2) if np.isfinite(est_rev) else np.nan,
                "CancelRate_pct_posthoc": round(cancel_pct, 2)
                if np.isfinite(cancel_pct)
                else np.nan,
                "rule": " AND ".join(conds) if conds else "(root)",
            }
        )

    leaf_df = pd.DataFrame(rows).sort_values(
        ["predicted_cluster", "val_n"], ascending=[True, False]
    )
    return leaf_df.reset_index(drop=True)


def _select_report_depth(
    n_clusters: int,
    max_depths: tuple[int, ...],
    report_depth_arg: str | int,
) -> int:
    """Choose an interpretable reporting depth (auto or explicit int)."""
    if isinstance(report_depth_arg, int):
        return report_depth_arg
    if str(report_depth_arg).isdigit():
        return int(report_depth_arg)
    # Auto: at least depth 3, and enough leaves (2^d >= n_clusters) while staying readable (<=5)
    needed = max(3, int(math.ceil(math.log2(max(2, n_clusters)))))
    needed = min(5, needed)
    if needed in max_depths:
        return needed
    return min(max_depths, key=lambda d: abs(d - needed))


def _md_table(df: pd.DataFrame) -> list[str]:
    """Render a DataFrame as a clean GitHub-flavored Markdown table."""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("N/A" if not np.isfinite(v) else f"{v:.4f}".rstrip("0").rstrip("."))
            else:
                vals.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return lines


def _plot_tree_diagram(
    tree_clf: DecisionTreeClassifier,
    feature_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Save a crisp visual decision tree diagram."""
    depth = int(tree_clf.get_depth())
    n_leaves = int(tree_clf.get_n_leaves())
    fig_w = max(18.0, min(36.0, n_leaves * 2.8))
    fig_h = max(7.5, depth * 2.7 + 2.2)
    font_size = 8 if n_leaves <= 10 else (7 if n_leaves <= 16 else 6)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    class_names = [_cluster_label_str(int(c)) for c in tree_clf.classes_]
    plot_tree(
        tree_clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        proportion=True,
        precision=2,
        fontsize=font_size,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_depth_vs_fidelity(
    sweep_df: pd.DataFrame,
    report_depth: int,
    title: str,
    out_path: Path,
) -> None:
    """Plot surrogate fidelity & partition agreement across max_depth values."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=160)
    depths = sweep_df["max_depth"]
    ax.plot(
        depths, 100.0 * sweep_df["train_accuracy"], "o--", label="Train Fidelity (Acc %)", alpha=0.8
    )
    ax.plot(
        depths, 100.0 * sweep_df["val_accuracy"], "s-", linewidth=2.2, label="Val Fidelity (Acc %)"
    )
    ax.plot(depths, 100.0 * sweep_df["val_macro_f1"], "^-", linewidth=2.0, label="Val Macro-F1 (%)")
    ax.plot(depths, 100.0 * sweep_df["val_ari"], "d:", linewidth=1.8, label="Val ARI (%)")
    ax.axvline(
        report_depth,
        color="#d62728",
        linestyle="--",
        alpha=0.75,
        label=f"Selected depth={report_depth}",
    )

    for _, row in sweep_df.iterrows():
        ax.annotate(
            f"{100.0 * row['val_accuracy']:.1f}%",
            (row["max_depth"], 100.0 * row["val_accuracy"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )

    ax.set_xlabel("Decision Tree max_depth")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(depths.tolist())
    ax.set_ylim(
        max(0.0, 100.0 * min(sweep_df["val_ari"].min(), sweep_df["val_macro_f1"].min()) - 8), 103
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(
    y_val: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Plot row-normalized confusion matrix with raw booking counts overlaid."""
    cm = confusion_matrix(y_val, y_pred, labels=classes)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(100.0 * cm, np.maximum(row_sums, 1))

    labels = [_cluster_label_str(int(c)) for c in classes]
    size = max(5.5, 0.85 * len(classes) + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.88), dpi=160)
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Recall (%)")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Surrogate Tree Predicted Cluster")
    ax.set_ylabel("Actual Clustering Model Label (Validation)")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val_pct = cm_pct[i, j]
            cnt = cm[i, j]
            color = "white" if val_pct >= 55 else "black"
            ax.text(
                j,
                i,
                f"{val_pct:.1f}%\n({cnt:,})",
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(
    imp_df: pd.DataFrame,
    title: str,
    out_path: Path,
    top_n: int = 12,
) -> None:
    """Plot impurity importance and validation permutation importance side by side."""
    plot_df = imp_df.head(top_n).iloc[::-1]
    y_pos = np.arange(len(plot_df))

    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, max(4.2, 0.45 * len(plot_df) + 1.8)), dpi=160, sharey=True
    )

    axes[0].barh(y_pos, 100.0 * plot_df["gini_importance"], color="#1f77b4", alpha=0.88)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["feature"])
    axes[0].set_xlabel("Tree Impurity Importance (%)")
    axes[0].set_title("Gini Split Importance (Train)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    axes[1].barh(
        y_pos,
        100.0 * plot_df["val_perm_importance_acc"],
        xerr=100.0 * plot_df["val_perm_std_acc"],
        color="#ff7f0e",
        alpha=0.88,
        capsize=3,
    )
    axes[1].set_xlabel("Accuracy Drop on Permutation (% pts)")
    axes[1].set_title("Validation Permutation Importance")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _write_model_markdown_report(
    summary: dict[str, Any],
    sweep_df: pd.DataFrame,
    per_cluster_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    leaf_df: pd.DataFrame,
    rules_text: str,
    out_path: Path,
) -> None:
    """Write a complete per-model Markdown decision tree validation report."""
    lines = [
        f"# {summary['display_name']} — Decision Tree Surrogate Validation Report",
        "",
        "## Overview",
        f"- **Model Key:** `{summary['model']}` | **Feature Space:** `{summary['feature_space']}` | **Tree Feature Mode:** `{summary['feature_mode']}`",
        f"- **Clusters Evaluated:** `{summary['n_clusters']}` (Train n = `{summary['n_train']:,}`, Val n = `{summary['n_val']:,}`)",
        f"- **Selected Surrogate Depth:** `max_depth={summary['report_depth']}` (actual depth `{summary['actual_depth']}`, `{summary['n_leaves']}` leaves)",
        f"- **Validation Surrogate Fidelity:** Accuracy = **`{100.0 * summary['val_accuracy']:.2f}%`**, Macro-F1 = **`{100.0 * summary['val_macro_f1']:.2f}%`**, Balanced Acc = **`{100.0 * summary['val_balanced_accuracy']:.2f}%`**",
        f"- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`{summary['val_ari']:.4f}`**, AMI = **`{summary['val_ami']:.4f}`**",
        f"- **Generalization Check (Train − Val Fidelity Gap):** `{100.0 * summary['fidelity_gap']:+.2f}% pts` | **Weighted Val Leaf Purity:** `{summary['val_leaf_purity_pct']:.2f}%`",
        "- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.",
        "",
        "## 1. Depth Sweep (Interpretability vs. Fidelity)",
        "",
        *_md_table(sweep_df),
        "",
        f"## 2. Per-Cluster Recoverability (Validation Set, depth={summary['report_depth']})",
        "",
        *_md_table(per_cluster_df),
        "",
        f"## 3. Feature Importances (Top 10, depth={summary['report_depth']})",
        "",
        *_md_table(imp_df.head(10)),
        "",
        f"## 4. Leaf Rules & Post-Hoc Business Outcomes (depth={summary['report_depth']})",
        "",
        *_md_table(
            leaf_df[
                [
                    "leaf_id",
                    "predicted_label",
                    "val_n",
                    "val_share_pct",
                    "val_purity_pct",
                    "ADR_mean_posthoc",
                    "CancelRate_pct_posthoc",
                    "rule",
                ]
            ]
        ),
        "",
        "## 5. Raw Decision Tree Rules (`export_text`)",
        "",
        "```text",
        rules_text.rstrip(),
        "```",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_decision_tree_profiling(
    *,
    model_key: str,
    display_name: str,
    feature_space: str,
    df_train: pd.DataFrame,
    train_labels: np.ndarray,
    df_val: pd.DataFrame,
    val_labels: np.ndarray,
    feature_cols: list[str],
    output_dir: Path,
    feature_mode: str = "model",
    max_depths: tuple[int, ...] = DEFAULT_DEPTH_SWEEP,
    report_depth: str | int = "auto",
    min_samples_leaf_frac: float = 0.005,
    class_weight: str | None = None,
    exclude_noise: bool = False,
) -> dict[str, Any]:
    """Unified surrogate Decision Tree profiling engine for any clustering model.

    Can be invoked directly by this CLI across all models OR imported and called from
    any existing `profile_*.py` script.
    """
    model_dir = Path(output_dir) / model_key
    fig_dir = model_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    y_train = np.asarray(train_labels, dtype=int)
    y_val = np.asarray(val_labels, dtype=int)
    tr_df = df_train.reset_index(drop=True)
    va_df = df_val.reset_index(drop=True)

    if exclude_noise:
        tr_mask = y_train != -1
        va_mask = y_val != -1
        tr_df = tr_df.loc[tr_mask].reset_index(drop=True)
        va_df = va_df.loc[va_mask].reset_index(drop=True)
        y_train = y_train[tr_mask]
        y_val = y_val[va_mask]

    X_train_dt, X_val_dt, encoded_names, raw_safe_cols = _prepare_tree_features(
        tr_df, va_df, feature_cols
    )

    n_clusters = int(len(np.unique(y_train)))
    min_leaf = max(25, int(round(min_samples_leaf_frac * len(y_train))))
    chosen_depth = _select_report_depth(n_clusters, max_depths, report_depth)

    sweep_rows: list[dict[str, Any]] = []
    fitted_trees: dict[int, DecisionTreeClassifier] = {}

    for depth in max_depths:
        clf = DecisionTreeClassifier(
            max_depth=int(depth),
            min_samples_leaf=min_leaf,
            class_weight=class_weight,
            random_state=SEED,
        )
        clf.fit(X_train_dt, y_train)
        fitted_trees[int(depth)] = clf

        tr_pred = clf.predict(X_train_dt)
        va_pred = clf.predict(X_val_dt)

        tr_acc = float(accuracy_score(y_train, tr_pred))
        va_acc = float(accuracy_score(y_val, va_pred))
        va_mf1 = float(f1_score(y_val, va_pred, average="macro", zero_division=0))
        va_wf1 = float(f1_score(y_val, va_pred, average="weighted", zero_division=0))
        va_bacc = float(balanced_accuracy_score(y_val, va_pred))
        va_ari = float(adjusted_rand_score(y_val, va_pred))
        va_ami = float(adjusted_mutual_info_score(y_val, va_pred))
        purity = float(_compute_leaf_purity(clf, X_val_dt, y_val))

        sweep_rows.append(
            {
                "max_depth": int(depth),
                "actual_depth": int(clf.get_depth()),
                "n_leaves": int(clf.get_n_leaves()),
                "train_accuracy": round(tr_acc, 4),
                "val_accuracy": round(va_acc, 4),
                "fidelity_gap": round(tr_acc - va_acc, 4),
                "val_macro_f1": round(va_mf1, 4),
                "val_weighted_f1": round(va_wf1, 4),
                "val_balanced_accuracy": round(va_bacc, 4),
                "val_ari": round(va_ari, 4),
                "val_ami": round(va_ami, 4),
                "val_leaf_purity_pct": round(purity, 2),
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)
    selected_tree = fitted_trees[chosen_depth]
    val_preds = selected_tree.predict(X_val_dt)
    classes = np.unique(np.concatenate([y_train, y_val]))

    # Per-cluster classification diagnostics on validation set
    prec, rec, f1_arr, supp = precision_recall_fscore_support(
        y_val, val_preds, labels=classes, zero_division=0
    )
    per_cluster_rows: list[dict[str, Any]] = []
    for cid, p_val, r_val, f_val, s_val in zip(classes, prec, rec, f1_arr, supp):
        cid_mask = y_val == cid
        n_sub = int(cid_mask.sum())
        if n_sub > 0:
            vals_u, cnts_u = np.unique(val_preds[cid_mask], return_counts=True)
            top_pred = _cluster_label_str(int(vals_u[int(np.argmax(cnts_u))]))
        else:
            top_pred = "N/A"
        per_cluster_rows.append(
            {
                "cluster": int(cid),
                "label": _cluster_label_str(int(cid)),
                "val_support": int(s_val),
                "val_share_pct": round(100.0 * int(s_val) / len(y_val), 2) if len(y_val) else 0.0,
                "precision": round(float(p_val), 4),
                "recall": round(float(r_val), 4),
                "f1": round(float(f_val), 4),
                "top_predicted_as": top_pred,
            }
        )
    per_cluster_df = pd.DataFrame(per_cluster_rows)

    # Feature importance: Gini + Validation Permutation Importance (sampled for speed if large)
    rng = np.random.default_rng(SEED)
    perm_n = min(len(X_val_dt), 5000)
    if perm_n < len(X_val_dt):
        perm_idx = rng.choice(len(X_val_dt), size=perm_n, replace=False)
        X_perm, y_perm = X_val_dt[perm_idx], y_val[perm_idx]
    else:
        X_perm, y_perm = X_val_dt, y_val

    perm_acc = permutation_importance(
        selected_tree,
        X_perm,
        y_perm,
        scoring="accuracy",
        n_repeats=5,
        random_state=SEED,
    )
    perm_f1 = permutation_importance(
        selected_tree,
        X_perm,
        y_perm,
        scoring="f1_macro",
        n_repeats=5,
        random_state=SEED,
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": encoded_names,
                "gini_importance": np.round(selected_tree.feature_importances_, 5),
                "val_perm_importance_acc": np.round(perm_acc.importances_mean, 5),
                "val_perm_std_acc": np.round(perm_acc.importances_std, 5),
                "val_perm_importance_macro_f1": np.round(perm_f1.importances_mean, 5),
            }
        )
        .sort_values(["val_perm_importance_acc", "gini_importance"], ascending=False)
        .reset_index(drop=True)
    )

    # Extract readable rules & post-hoc leaf summary
    rules_text = export_text(selected_tree, feature_names=encoded_names, decimals=2)
    leaf_df = _extract_leaf_rules_table(selected_tree, encoded_names, X_val_dt, y_val, va_df)

    # Build summary record for cross-model table
    sel_row = sweep_df[sweep_df["max_depth"] == chosen_depth].iloc[0]
    d3_row = sweep_df[sweep_df["max_depth"] == 3]
    d4_row = sweep_df[sweep_df["max_depth"] == 4]

    summary = {
        "model": model_key,
        "display_name": display_name,
        "feature_space": feature_space,
        "feature_mode": feature_mode,
        "n_raw_features": len(raw_safe_cols),
        "n_encoded_features": len(encoded_names),
        "n_clusters": n_clusters,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "report_depth": int(chosen_depth),
        "actual_depth": int(sel_row["actual_depth"]),
        "n_leaves": int(sel_row["n_leaves"]),
        "depth3_val_accuracy": float(d3_row.iloc[0]["val_accuracy"])
        if not d3_row.empty
        else np.nan,
        "depth4_val_accuracy": float(d4_row.iloc[0]["val_accuracy"])
        if not d4_row.empty
        else np.nan,
        "train_accuracy": float(sel_row["train_accuracy"]),
        "val_accuracy": float(sel_row["val_accuracy"]),
        "fidelity_gap": float(sel_row["fidelity_gap"]),
        "val_macro_f1": float(sel_row["val_macro_f1"]),
        "val_balanced_accuracy": float(sel_row["val_balanced_accuracy"]),
        "val_ari": float(sel_row["val_ari"]),
        "val_ami": float(sel_row["val_ami"]),
        "val_leaf_purity_pct": float(sel_row["val_leaf_purity_pct"]),
        "top_feature_1": str(imp_df.iloc[0]["feature"]) if len(imp_df) > 0 else "",
        "top_feature_2": str(imp_df.iloc[1]["feature"]) if len(imp_df) > 1 else "",
    }

    # Save tabular & text outputs
    sweep_df.to_csv(model_dir / "dt_depth_sweep.csv", index=False)
    per_cluster_df.to_csv(model_dir / "dt_per_cluster_metrics.csv", index=False)
    imp_df.to_csv(model_dir / "dt_feature_importance.csv", index=False)
    leaf_df.to_csv(model_dir / "dt_leaf_summary.csv", index=False)
    (model_dir / "dt_rules.txt").write_text(rules_text, encoding="utf-8")
    _write_model_markdown_report(
        summary,
        sweep_df,
        per_cluster_df,
        imp_df,
        leaf_df,
        rules_text,
        model_dir / "dt_validation_summary.md",
    )

    # Save figures
    _plot_tree_diagram(
        selected_tree,
        encoded_names,
        f"{display_name} — Surrogate Decision Tree (depth={chosen_depth}, Val Acc={100.0 * summary['val_accuracy']:.1f}%)",
        fig_dir / "01_decision_tree_diagram.png",
    )
    _plot_depth_vs_fidelity(
        sweep_df,
        chosen_depth,
        f"{display_name} — Surrogate Tree Depth vs. Validation Fidelity",
        fig_dir / "02_depth_vs_fidelity.png",
    )
    _plot_confusion_matrix(
        y_val,
        val_preds,
        classes,
        f"{display_name} — Validation Confusion Matrix (depth={chosen_depth})",
        fig_dir / "03_confusion_matrix.png",
    )
    _plot_feature_importance(
        imp_df,
        f"{display_name} — Feature Importance (depth={chosen_depth})",
        fig_dir / "04_feature_importance.png",
    )

    return {
        "summary": summary,
        "sweep": sweep_df,
        "per_cluster": per_cluster_df,
        "importance": imp_df,
        "leaves": leaf_df,
        "tree": selected_tree,
    }


def _plot_cross_model_comparison(
    comp_df: pd.DataFrame,
    all_sweeps: dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    """Create a 2-panel cross-model comparison chart: fidelity bars + depth curves."""
    fig_h = max(6.2, 0.72 * len(comp_df) + 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, fig_h), dpi=170)

    # Left panel: Grouped bar chart of Val Accuracy, Val Macro-F1, Val ARI
    plot_df = comp_df.sort_values("val_accuracy", ascending=True)
    y_pos = np.arange(len(plot_df))
    h = 0.26

    axes[0].barh(
        y_pos + h,
        100.0 * plot_df["val_accuracy"],
        height=h,
        label="Val Fidelity (Acc %)",
        color="#1f77b4",
    )
    axes[0].barh(
        y_pos, 100.0 * plot_df["val_macro_f1"], height=h, label="Val Macro-F1 (%)", color="#2ca02c"
    )
    axes[0].barh(
        y_pos - h, 100.0 * plot_df["val_ari"], height=h, label="Val ARI (%)", color="#ff7f0e"
    )

    labels = [
        f"{r.display_name}\n(k={int(r.n_clusters)}, d={int(r.report_depth)})"
        for r in plot_df.itertuples()
    ]
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlabel("Validation Score (%)")
    axes[0].set_xlim(0, 112)
    axes[0].set_title("Surrogate Tree Validation Fidelity by Model", fontweight="bold", pad=24)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )

    for i, r in enumerate(plot_df.itertuples()):
        axes[0].text(
            100.0 * r.val_accuracy + 1.0,
            i + h,
            f"{100.0 * r.val_accuracy:.1f}%",
            va="center",
            fontsize=8,
        )

    # Right panel: Depth vs. Val Fidelity curves overlaid across models (solid=main, dashed=2D PCA)
    cmap = plt.get_cmap("tab10")
    family_colors = {
        "kmeans": cmap(0),
        "agglomerative": cmap(4),
        "gmm": cmap(1),
        "hdbscan_trial_a": cmap(2),
        "hdbscan_2d": cmap(2),
        "hdbscan_continuous": cmap(9),
        "emeans": cmap(5),
    }
    for idx_r, r in enumerate(comp_df.itertuples()):
        sw = all_sweeps[r.model]
        is_2d = str(r.model).endswith("_2d")
        base_family = str(r.model).removesuffix("_2d")
        color = family_colors.get(str(r.model), family_colors.get(base_family, cmap(idx_r % 10)))
        axes[1].plot(
            sw["max_depth"],
            100.0 * sw["val_accuracy"],
            marker="^" if is_2d else "o",
            linestyle="--" if is_2d else "-",
            linewidth=1.9 if is_2d else 2.2,
            alpha=0.88,
            color=color,
            label=f"{r.display_name} (k={int(r.n_clusters)})",
        )
    axes[1].set_xlabel("Decision Tree max_depth")
    axes[1].set_ylabel("Validation Surrogate Fidelity (Acc %)")
    axes[1].set_title(
        "Interpretability vs. Fidelity Trade-Off (Solid = Main, Dashed = 2D PCA)", fontweight="bold"
    )
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=7.8, ncol=1 if len(comp_df) <= 7 else 2)

    fig.suptitle(
        "Cross-Model Decision Tree Surrogate Validation Comparison", fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _write_cross_model_markdown(
    comp_df: pd.DataFrame,
    feature_mode: str,
    out_path: Path,
) -> None:
    """Write unified cross-model comparison summary report."""
    display_cols = [
        "display_name",
        "feature_space",
        "n_clusters",
        "report_depth",
        "n_leaves",
        "depth3_val_accuracy",
        "depth4_val_accuracy",
        "val_accuracy",
        "val_macro_f1",
        "val_ari",
        "fidelity_gap",
        "top_feature_1",
        "top_feature_2",
    ]
    ranked = comp_df.sort_values(["val_accuracy", "val_macro_f1"], ascending=False).reset_index(
        drop=True
    )
    best = ranked.iloc[0]

    lines = [
        "# Cross-Model Decision Tree Surrogate Validation Summary",
        "",
        f"- **Tree Feature Mode:** `{feature_mode}` (unscaled pre-arrival features only; `ADR` and `IsCanceled` strictly excluded from tree inputs).",
        "- **Validation Protocol:** Surrogate `DecisionTreeClassifier` fitted strictly on the 70% training split and evaluated on the 20% validation split (10% holdout untouched).",
        f"- **Most Rule-Interpretable Clustering:** **{best['display_name']}** — Validation Fidelity **`{100.0 * best['val_accuracy']:.2f}%`**, Macro-F1 **`{100.0 * best['val_macro_f1']:.2f}%`**, ARI **`{best['val_ari']:.4f}`** at `max_depth={int(best['report_depth'])}` (`{int(best['n_leaves'])}` leaves).",
        "",
        "## Cross-Model Comparison Table (Ranked by Validation Surrogate Fidelity)",
        "",
        *_md_table(ranked[display_cols]),
        "",
        "## How to Read These Metrics",
        "- **`val_accuracy` (Surrogate Fidelity):** Share of unseen validation bookings where a simple shallow decision tree reproduces the clustering model's exact cluster label.",
        "- **`depth3_val_accuracy` / `depth4_val_accuracy`:** Fixed-depth apples-to-apples fidelity comparison across all models regardless of `k`.",
        "- **`val_macro_f1`:** Equal-weight recoverability across all clusters (catches cases where small clusters have blurry rules).",
        "- **`val_ari`:** Chance-adjusted partition agreement between the clustering model and its surrogate tree on validation data.",
        "- **`fidelity_gap` (`train_accuracy - val_accuracy`):** Small gaps (near `0.00`) confirm the extracted business rules generalize stably out of sample.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _resolve_requested_models(requested: list[str]) -> list[ModelSpec]:
    """Expand CLI model tokens ('main', 'all', '2d', or individual keys)."""
    selected_keys: list[str] = []
    for token in requested:
        tok = token.lower().strip()
        if tok == "main":
            selected_keys.extend(k for k, s in MODEL_REGISTRY.items() if s.group == "main")
        elif tok == "2d":
            selected_keys.extend(k for k, s in MODEL_REGISTRY.items() if s.group == "2d")
        elif tok == "all":
            selected_keys.extend(MODEL_REGISTRY.keys())
        elif tok in MODEL_REGISTRY:
            selected_keys.append(tok)
        else:
            valid = ", ".join(["main", "2d", "all", *MODEL_REGISTRY.keys()])
            raise ValueError(f"Unknown model key {token!r}. Valid choices: {valid}")

    deduped = list(dict.fromkeys(selected_keys))
    return [MODEL_REGISTRY[k] for k in deduped]


def run_all_decision_tree_profiles(
    *,
    models: list[str] | None = None,
    data_path: Path = DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    feature_mode: str = "model",
    max_depths: tuple[int, ...] = DEFAULT_DEPTH_SWEEP,
    report_depth: str | int = "auto",
    min_samples_leaf_frac: float = 0.005,
    class_weight: str | None = None,
    exclude_noise: bool = False,
) -> pd.DataFrame:
    """Run unified Decision Tree surrogate validation across all requested saved models."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = _resolve_requested_models(models or ["all"])
    _, (df_train, df_val, _), feature_groups = load_phase1_data(data_path)
    fallback_features = list(feature_groups.all_features)

    summaries: list[dict[str, Any]] = []
    all_sweeps: dict[str, pd.DataFrame] = {}

    for spec in specs:
        if not spec.model_path.exists():
            print(f"[SKIP] {spec.key}: saved artifact not found at {spec.model_path}")
            continue

        loaded = load_model_predictions(spec, df_train, df_val, fallback_features)
        tree_features = (
            loaded.model_feature_names
            if feature_mode == "model"
            else list(dict.fromkeys([*loaded.model_feature_names, *EXTENDED_PREARRIVAL_FEATURES]))
        )

        result = run_decision_tree_profiling(
            model_key=loaded.key,
            display_name=loaded.display_name,
            feature_space=loaded.feature_space,
            df_train=loaded.df_train,
            train_labels=loaded.train_labels,
            df_val=loaded.df_val,
            val_labels=loaded.val_labels,
            feature_cols=tree_features,
            output_dir=output_dir,
            feature_mode=feature_mode,
            max_depths=max_depths,
            report_depth=report_depth,
            min_samples_leaf_frac=min_samples_leaf_frac,
            class_weight=class_weight,
            exclude_noise=exclude_noise,
        )
        summaries.append(result["summary"])
        all_sweeps[loaded.key] = result["sweep"]

        s = result["summary"]
        print(
            f"[DONE] {s['display_name']:<28s} | k={s['n_clusters']:<2d} | depth={s['report_depth']} "
            f"(leaves={s['n_leaves']:<2d}) | Val Acc={100.0 * s['val_accuracy']:5.2f}% | "
            f"Macro-F1={100.0 * s['val_macro_f1']:5.2f}% | ARI={s['val_ari']:.4f} | "
            f"Top: {s['top_feature_1']}",
            flush=True,
        )

    if not summaries:
        print("No models were profiled.")
        return pd.DataFrame()

    comp_df = (
        pd.DataFrame(summaries)
        .sort_values(["val_accuracy", "val_macro_f1"], ascending=False)
        .reset_index(drop=True)
    )

    comp_df.to_csv(output_dir / "cross_model_dt_comparison.csv", index=False)
    _plot_cross_model_comparison(comp_df, all_sweeps, output_dir / "cross_model_dt_comparison.png")
    _write_cross_model_markdown(comp_df, feature_mode, output_dir / "cross_model_dt_summary.md")

    print("\n=== Cross-Model Decision Tree Surrogate Validation Summary ===")
    print_cols = [
        "display_name",
        "n_clusters",
        "report_depth",
        "n_leaves",
        "depth3_val_accuracy",
        "depth4_val_accuracy",
        "val_accuracy",
        "val_macro_f1",
        "val_ari",
        "fidelity_gap",
        "top_feature_1",
    ]
    print(comp_df[print_cols].to_string(index=False))
    print("\nOutputs saved to:", output_dir.resolve())
    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Models to profile: 'all' (6 main + 5 2D PCA models, default), 'main', '2d', or specific keys "
        f"({', '.join(MODEL_REGISTRY.keys())}).",
    )
    parser.add_argument(
        "--feature-mode",
        choices=("model", "extended"),
        default="model",
        help="'model' explains clusters using each model's exact unscaled clustering features; "
        "'extended' adds all pre-arrival booking features (still excluding ADR & IsCanceled).",
    )
    parser.add_argument(
        "--report-depth",
        default="auto",
        help="Surrogate tree max_depth for detailed report/plots ('auto' or integer, e.g. 3 or 4).",
    )
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced"),
        default="none",
        help="Optional class_weight for DecisionTreeClassifier.",
    )
    parser.add_argument(
        "--exclude-noise",
        action="store_true",
        help="Exclude noise label (-1) if present in train/val labels.",
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    run_all_decision_tree_profiles(
        models=args.models,
        data_path=args.data,
        output_dir=args.output_dir,
        feature_mode=args.feature_mode,
        report_depth=args.report_depth,
        class_weight=None if args.class_weight == "none" else args.class_weight,
        exclude_noise=args.exclude_noise,
    )


if __name__ == "__main__":
    main()
