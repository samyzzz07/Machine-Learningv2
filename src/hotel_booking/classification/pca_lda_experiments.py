"""
Leak-Free PCA & LDA Experiments for Every Tuned Model (Problems 4, 5, 6 Resolved).

Fixes included:
  - Problem 4: OutOfFoldLDA uses StratifiedGroupKFold with exact training groups
               routed via sklearn metadata routing (zero group crossing inside LDA).
  - Problem 5: All comparisons run strictly on CV (X_train only); X_test is NOT touched.
  - Problem 6: Complete PCA Explained-Variance Analysis on scaled numerical features only
               (per-component individual variance, cumulative variance, retained component
               counts, and dedicated scree + cumulative figure) AND Numerical-Only PCA
               tested inside ColumnTransformer alongside full-matrix PCA/LDA comparisons.

Run from project root:
    python src/hotel_booking/classification/pca_lda_experiments.py
or for one model:
    python src/hotel_booking/classification/pca_lda_experiments.py --model rf --mode all
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

sklearn.set_config(enable_metadata_routing=True)

from hotel_booking.classification.data_split import split_data
from hotel_booking.classification.feature_transformer import NUMERICAL_FEATURES
from hotel_booking.classification.hgb_tuned import build_final_hgb
from hotel_booking.classification.lr_tuned import build_final_lr
from hotel_booking.classification.preprocessing import (
    ADDITIONAL_FEATURES,
    MakeClassificationCSV,
)
from hotel_booking.classification.rf_tuned import build_final_rf

# ==================== CONFIGURATION ====================

OUTPUT_DIR = ROOT / "outputs/results/pca_lda_experiments"
N_SPLITS = 3
RANDOM_STATE = 42
MAX_ALLOWED_GAP_PP = 2.0


# ==================== GROUP-AWARE OUT-OF-FOLD LDA ====================


class OutOfFoldLDA(BaseEstimator, TransformerMixin):
    """
    Group-aware out-of-fold LDA transformer (Problem 4 fix).
    Uses StratifiedGroupKFold inside fit_transform() so duplicate-feature booking
    groups never cross internal LDA folds.
    """

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        self.full_lda_ = LinearDiscriminantAnalysis(n_components=1, solver="svd")
        self.full_lda_.fit(np.asarray(X), np.asarray(y))
        return self

    def fit_transform(self, X, y, groups=None):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)

        if groups is None:
            # fallback: group identical transformed rows so duplicates stay together
            groups_arr = (
                pd.DataFrame(X_arr)
                .groupby(list(range(X_arr.shape[1])), sort=False)
                .ngroup()
                .to_numpy()
            )
        else:
            groups_arr = np.asarray(groups)

        oof = np.zeros((len(X_arr), 1), dtype=float)
        cv = StratifiedGroupKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        for tr_idx, va_idx in cv.split(X_arr, y_arr, groups_arr):
            assert len(set(groups_arr[tr_idx]) & set(groups_arr[va_idx])) == 0
            lda = LinearDiscriminantAnalysis(n_components=1, solver="svd")
            lda.fit(X_arr[tr_idx], y_arr[tr_idx])
            oof[va_idx] = lda.transform(X_arr[va_idx])

        self.fit(X_arr, y_arr, groups=groups_arr)
        return oof

    def transform(self, X):
        return self.full_lda_.transform(np.asarray(X))


def make_group_oof_lda(n_splits=5, random_state=42):
    """Return an OutOfFoldLDA configured to receive groups via sklearn metadata routing."""
    return OutOfFoldLDA(n_splits=n_splits, random_state=random_state).set_fit_request(groups=True)


def fit_pipeline_with_groups(pipe, X, y, groups):
    """Fit any sklearn Pipeline, routing groups only when a step consumes groups."""
    if "groups" in pipe.get_metadata_routing().consumes("fit", ["groups"]):
        return pipe.fit(X, y, groups=groups)
    return pipe.fit(X, y)


# ==================== PCA EXPLAINED-VARIANCE ANALYSIS (NUMERICAL ONLY) ====================


def run_pca_explained_variance_analysis(X_train, out_dir=OUTPUT_DIR):
    """
    Complete PCA Explained-Variance Analysis strictly on X_train's scaled numerical
    features (Problem 6 fix):
      - Individual component explained variance
      - Cumulative explained variance
      - Retained component counts at 80%, 90%, 95%, 99%
      - Dedicated two-panel scree + cumulative variance graph
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    num_cols = [
        c for c in NUMERICAL_FEATURES + ["ADR", "TotalOfSpecialRequests"] if c in X_train.columns
    ]

    X_num_scaled = StandardScaler().fit_transform(X_train[num_cols])
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_num_scaled)

    ind_var = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(ind_var)
    n_total = len(ind_var)

    k80 = int(np.searchsorted(cum_var, 0.80) + 1)
    k90 = int(np.searchsorted(cum_var, 0.90) + 1)
    k95 = int(np.searchsorted(cum_var, 0.95) + 1)
    k99 = int(np.searchsorted(cum_var, 0.99) + 1)

    per_comp_df = pd.DataFrame(
        {
            "Component": [f"PC{i + 1}" for i in range(n_total)],
            "Individual_Variance": ind_var,
            "Cumulative_Variance": cum_var,
            "Retained_80pct": [i < k80 for i in range(n_total)],
            "Retained_90pct": [i < k90 for i in range(n_total)],
            "Retained_95pct": [i < k95 for i in range(n_total)],
        }
    )
    per_comp_df.to_csv(out_dir / "pca_numerical_explained_variance.csv", index=False)

    thresholds_df = pd.DataFrame(
        [
            {
                "Target_Variance": "80%",
                "Total_Numerical_Features": n_total,
                "Retained_Components": k80,
            },
            {
                "Target_Variance": "90%",
                "Total_Numerical_Features": n_total,
                "Retained_Components": k90,
            },
            {
                "Target_Variance": "95%",
                "Total_Numerical_Features": n_total,
                "Retained_Components": k95,
            },
            {
                "Target_Variance": "99%",
                "Total_Numerical_Features": n_total,
                "Retained_Components": k99,
            },
        ]
    )
    thresholds_df.to_csv(out_dir / "pca_numerical_retained_summary.csv", index=False)

    # Dedicated explained-variance plot (individual scree bars + cumulative curve)
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    x = np.arange(1, n_total + 1)

    bars = ax1.bar(x, ind_var, alpha=0.65, label="Individual Explained Variance")
    ax1.plot(
        x, cum_var, marker="o", linewidth=2, color="tab:red", label="Cumulative Explained Variance"
    )

    for thresh, k, ls in [(0.90, k90, "--"), (0.95, k95, ":")]:
        ax1.axhline(thresh, linestyle=ls, color="gray", alpha=0.7)
        ax1.axvline(k, linestyle=ls, color="gray", alpha=0.5)
        ax1.annotate(
            f"{int(thresh * 100)}% ({k} PCs)",
            xy=(k, thresh),
            xytext=(min(k + 0.3, n_total - 2.5), thresh - 0.08),
            fontsize=9,
        )

    for b, val in zip(bars, ind_var):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + 0.012,
            f"{val * 100:.1f}%",
            ha="center",
            fontsize=7.5,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"PC{i}" for i in x])
    ax1.set_xlabel("Principal Component (Scaled Numerical Features Only)")
    ax1.set_ylabel("Explained Variance Ratio")
    ax1.set_title(
        f"PCA Explained Variance Analysis ({n_total} Scaled Numerical Features, X_train Only)"
    )
    ax1.set_ylim(0, 1.08)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="center right")

    fig.tight_layout()
    fig.savefig(out_dir / "pca_numerical_explained_variance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 85)
    print(f"PCA EXPLAINED-VARIANCE ANALYSIS ({n_total} SCALED NUMERICAL FEATURES, X_TRAIN ONLY)")
    print("=" * 85)
    print(per_comp_df.round(4).to_string(index=False))
    print(
        f"\nRetained components -> 80%: {k80}/{n_total} | 90%: {k90}/{n_total} | 95%: {k95}/{n_total} | 99%: {k99}/{n_total}"
    )
    return per_comp_df, thresholds_df


# ==================== PREPROCESSOR & VARIANT BUILDERS ====================


def build_numerical_only_pca_preprocessor(orig_pre, variance=0.95):
    """Apply PCA ONLY to scaled numerical features; leave categoricals & binaries untouched."""
    transformers = []
    for name, trans, cols in orig_pre.transformers:
        if name == "numerical":
            transformers.append(
                (
                    "numerical_pca",
                    Pipeline(
                        [
                            ("scaler", clone(trans)),
                            ("pca", PCA(n_components=variance, random_state=RANDOM_STATE)),
                        ]
                    ),
                    cols,
                )
            )
        else:
            t_copy = trans if isinstance(trans, str) else clone(trans)
            transformers.append((name, t_copy, cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_rf_joined_oof_lda():
    """Improved RF Tuned: Original features + 1 group-aware Out-of-Fold LDA feature."""
    base = build_final_rf()
    return Pipeline(
        [
            ("preprocessor", clone(base.named_steps["preprocessor"])),
            (
                "dr",
                FeatureUnion(
                    [
                        ("orig", "passthrough"),
                        ("oof_lda", make_group_oof_lda(n_splits=5, random_state=RANDOM_STATE)),
                    ]
                ),
            ),
            ("classifier", clone(base.named_steps["classifier"])),
        ]
    )


def build_variants(base_pipeline, mode="all"):
    pre = base_pipeline.named_steps["preprocessor"]
    clf = base_pipeline.named_steps["classifier"]

    variants = {
        "None (Original)": (
            "Baseline",
            Pipeline([("preprocessor", clone(pre)), ("classifier", clone(clf))]),
        )
    }

    if mode in ("separate", "all"):
        variants["Num-Only PCA (95%)"] = (
            "Numerical-PCA",
            Pipeline(
                [
                    ("preprocessor", build_numerical_only_pca_preprocessor(pre, variance=0.95)),
                    ("classifier", clone(clf)),
                ]
            ),
        )
        variants["Sep: Full PCA (95%)"] = (
            "Separate",
            Pipeline(
                [
                    ("preprocessor", clone(pre)),
                    ("dr", PCA(n_components=0.95, random_state=RANDOM_STATE)),
                    ("classifier", clone(clf)),
                ]
            ),
        )
        variants["Sep: LDA Only (1)"] = (
            "Separate",
            Pipeline(
                [
                    ("preprocessor", clone(pre)),
                    ("dr", LinearDiscriminantAnalysis(n_components=1)),
                    ("classifier", clone(clf)),
                ]
            ),
        )

    if mode in ("joined", "all"):
        variants["Join: Orig + Group-OOF-LDA (1)"] = (
            "Joined",
            Pipeline(
                [
                    ("preprocessor", clone(pre)),
                    (
                        "dr",
                        FeatureUnion(
                            [
                                ("orig", "passthrough"),
                                (
                                    "oof_lda",
                                    make_group_oof_lda(n_splits=5, random_state=RANDOM_STATE),
                                ),
                            ]
                        ),
                    ),
                    ("classifier", clone(clf)),
                ]
            ),
        )
        variants["Join: Orig + PCA(10) + OOF-LDA(1)"] = (
            "Joined",
            Pipeline(
                [
                    ("preprocessor", clone(pre)),
                    (
                        "dr",
                        FeatureUnion(
                            [
                                ("orig", "passthrough"),
                                ("pca", PCA(n_components=10, random_state=RANDOM_STATE)),
                                (
                                    "oof_lda",
                                    make_group_oof_lda(n_splits=5, random_state=RANDOM_STATE),
                                ),
                            ]
                        ),
                    ),
                    ("classifier", clone(clf)),
                ]
            ),
        )

    return variants


# ==================== STRICT CV-ONLY EVALUATION ====================


def evaluate_cv_only(pipe, X_train, y_train, groups_train, splits):
    """Evaluate strictly on StratifiedGroupKFold CV (X_train only, routing groups)."""
    train_aucs, val_aucs, pr_aucs, accs, precs, recs, f1s, times = [], [], [], [], [], [], [], []
    n_dims = None

    for tr_idx, va_idx in splits:
        X_tr, y_tr, g_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx], groups_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]

        m = clone(pipe)
        t0 = time.perf_counter()
        fit_pipeline_with_groups(m, X_tr, y_tr, g_tr)
        times.append(time.perf_counter() - t0)

        if n_dims is None:
            X_s = m.named_steps["preprocessor"].transform(X_va.iloc[:5])
            if "dr" in m.named_steps:
                X_s = m.named_steps["dr"].transform(X_s)
            n_dims = int(X_s.shape[1])

        tr_p = m.predict_proba(X_tr)[:, 1]
        va_p = m.predict_proba(X_va)[:, 1]
        va_pred = (va_p >= 0.5).astype(int)

        train_aucs.append(roc_auc_score(y_tr, tr_p))
        val_aucs.append(roc_auc_score(y_va, va_p))
        pr_aucs.append(average_precision_score(y_va, va_p))
        accs.append(accuracy_score(y_va, va_pred))
        precs.append(precision_score(y_va, va_pred, zero_division=0))
        recs.append(recall_score(y_va, va_pred, zero_division=0))
        f1s.append(f1_score(y_va, va_pred, zero_division=0))

    tr_auc = float(np.mean(train_aucs))
    va_auc = float(np.mean(val_aucs))
    return {
        "Dims": n_dims,
        "Train AUC": tr_auc,
        "Val ROC-AUC": va_auc,
        "AUC Gap (pp)": (tr_auc - va_auc) * 100.0,
        "Val PR-AUC": float(np.mean(pr_aucs)),
        "Val Acc": float(np.mean(accs)),
        "Val Prec": float(np.mean(precs)),
        "Val Rec": float(np.mean(recs)),
        "Val F1": float(np.mean(f1s)),
        "Fit Time (s)": float(np.mean(times)),
    }


def plot_results(df):
    models = df["Model"].unique()
    methods = list(df["Method"].unique())
    x = np.arange(len(models))
    width = 0.80 / len(methods)

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, method in enumerate(methods):
        vals = [
            df.loc[(df["Model"] == m) & (df["Method"] == method), "Val ROC-AUC"].values[0]
            for m in models
        ]
        offset = (i - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=method)
        ax.bar_label(bars, fmt="%.4f", fontsize=7, padding=2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Validation ROC-AUC (3-Fold StratifiedGroupKFold)")
    ax.set_title("Numerical-Only PCA, Separate PCA/LDA, and Group-Aware Joined OOF-LDA")
    ax.set_ylim(0.75, 0.92)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pca_lda_separate_vs_joined.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==================== MAIN ====================


def main():
    parser = argparse.ArgumentParser(description="Group-Aware PCA & LDA Experiments (CV Only)")
    parser.add_argument("--model", choices=["all", "hgb", "rf", "lr"], default="all")
    parser.add_argument("--mode", choices=["all", "separate", "joined"], default="all")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 85)
    print("PCA & LDA EXPERIMENTS (CV ONLY, GROUP-AWARE OOF-LDA, NUMERICAL-ONLY PCA)")
    print("=" * 85)

    df = MakeClassificationCSV(include_additional=True)
    group_features = [
        col for col in df.columns if col != "IsCanceled" and col not in ADDITIONAL_FEATURES
    ]
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_data(
        df, group_features=group_features
    )
    splits = list(
        StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(
            X_train, y_train, groups_train
        )
    )

    # Problem 6: Complete PCA explained-variance analysis on scaled numerical features only
    run_pca_explained_variance_analysis(X_train, out_dir=OUTPUT_DIR)

    tuned_models = {
        "hgb": ("HGB Tuned", build_final_hgb()),
        "rf": ("RF Tuned", build_final_rf()),
        "lr": ("LR Tuned", build_final_lr()),
    }
    selected_keys = list(tuned_models.keys()) if args.model == "all" else [args.model]

    rows = []
    decisions = {}

    for key in selected_keys:
        model_label, base_pipe = tuned_models[key]
        print(f"\n==================== {model_label} (CV ONLY) ====================")
        variants = build_variants(base_pipe, mode=args.mode)

        model_rows = []
        orig_auc = None

        for method_name, (style, pipe) in variants.items():
            m = evaluate_cv_only(pipe, X_train, y_train, groups_train, splits)
            if orig_auc is None:
                orig_auc = m["Val ROC-AUC"]
            delta = m["Val ROC-AUC"] - orig_auc
            row = {
                "Model": model_label,
                "Style": style,
                "Method": method_name,
                "Delta AUC": delta,
                **m,
            }
            rows.append(row)
            model_rows.append(row)
            print(
                f"  {method_name:35s} | Dims={m['Dims']:3d} | Val AUC={m['Val ROC-AUC']:.4f} "
                f"({delta:+.4f}) | Gap={m['AUC Gap (pp)']:+.2f}pp | F1={m['Val F1']:.4f} | "
                f"Acc={m['Val Acc']:.4f} | {m['Fit Time (s)']:.1f}s"
            )

        valid_low_gap = [r for r in model_rows if r["AUC Gap (pp)"] <= MAX_ALLOWED_GAP_PP]
        best_low = max(valid_low_gap or model_rows, key=lambda r: r["Val ROC-AUC"])
        rec = (
            "KEEP ORIGINAL (None)"
            if best_low["Method"] == "None (Original)" or best_low["Delta AUC"] < 0.001
            else f"KEEP {best_low['Method']}"
        )
        decisions[model_label] = {
            "original_cv_auc": round(orig_auc, 4),
            "selected_method": best_low["Method"],
            "selected_cv_auc": round(best_low["Val ROC-AUC"], 4),
            "selected_gap_pp": round(best_low["AUC Gap (pp)"], 2),
            "recommendation": rec,
        }

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUTPUT_DIR / "pca_lda_separate_vs_joined.csv", index=False)
    (OUTPUT_DIR / "decisions_summary_v2.json").write_text(
        json.dumps(decisions, indent=2), encoding="utf-8"
    )

    if len(selected_keys) == 3:
        plot_results(res_df)

    print("\n" + "=" * 95)
    print("FINAL DECISIONS PER TUNED MODEL (STRICTLY FROM CV — X_TEST NOT TOUCHED)")
    print("=" * 95)
    for m_name, info in decisions.items():
        print(
            f"  {m_name:10s} -> {info['recommendation']} "
            f"(Orig={info['original_cv_auc']:.4f} vs {info['selected_method']}={info['selected_cv_auc']:.4f}, "
            f"Gap={info['selected_gap_pp']}pp)"
        )
    print("\nSaved results & plots to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
