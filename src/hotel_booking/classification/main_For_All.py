import argparse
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

import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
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
from hotel_booking.classification.hgb_tuned import build_final_hgb
from hotel_booking.classification.lr_tuned import (
    LR_BASELINE_PARAMS,
    build_final_lr,
    build_tuned_lr,
)
from hotel_booking.classification.models import (
    HGB_FEATURES,
    LR_FEATURES,
    NN_FEATURES,
    RF_FEATURES,
    SVM_FEATURES,
    build_hgb,
    build_rf,
    build_selected_preprocessor,
    build_svm,
)
from hotel_booking.classification.pca_lda_experiments import (
    build_numerical_only_pca_preprocessor,
    fit_pipeline_with_groups,
    make_group_oof_lda,
    run_pca_explained_variance_analysis,
)
from hotel_booking.classification.preprocessing import (
    ADDITIONAL_FEATURES,
    MakeClassificationCSV,
)
from hotel_booking.classification.rf_tuned import build_final_rf
from hotel_booking.classification.svm_tuned import build_final_svm

# optional torch import for NN
try:
    import torch

    from hotel_booking.classification.nn_final import build_final_nn
    from hotel_booking.classification.nn_tuned import (
        NN_BASELINE_PARAMS,
        build_tuned_nn,
    )

    TORCH_AVAILABLE = True
    NN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    TORCH_AVAILABLE = False
    NN_DEVICE = "cpu"


# ==================== PATHS & SETTINGS ====================

OUTPUT_DIR = ROOT / "outputs/results/main_for_all"

N_SPLITS = 3
RANDOM_STATE = 42
MAX_GAP_PP = 2.0


# ==================== EXTRA MODEL BUILDERS ====================


def build_final_lgbm():
    preprocessor = build_selected_preprocessor(HGB_FEATURES)
    model = LGBMClassifier(
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


# ==================== PCA & LDA VARIANTS ====================


def add_dr_variants(model_name, base_pipeline):
    pre = base_pipeline.named_steps["preprocessor"]
    clf = base_pipeline.named_steps["classifier"]

    return [
        # numerical-only PCA (keeps OHE categoricals & binaries intact)
        (
            f"{model_name} + Num-PCA(95%)",
            Pipeline(
                [
                    ("preprocessor", build_numerical_only_pca_preprocessor(pre, variance=0.95)),
                    ("classifier", clone(clf)),
                ]
            ),
        ),
        # full-matrix separate replacement
        (
            f"{model_name} + Full-PCA(95%)",
            Pipeline(
                [
                    ("preprocessor", clone(pre)),
                    ("dr", PCA(n_components=0.95, random_state=RANDOM_STATE)),
                    ("classifier", clone(clf)),
                ]
            ),
        ),
        (
            f"{model_name} + LDA(1)",
            Pipeline(
                [
                    ("preprocessor", clone(pre)),
                    ("dr", LinearDiscriminantAnalysis(n_components=1)),
                    ("classifier", clone(clf)),
                ]
            ),
        ),
        # joined augmentation (group-aware OOF-LDA)
        (
            f"{model_name} + Orig+OOF-LDA",
            Pipeline(
                [
                    ("preprocessor", clone(pre)),
                    (
                        "dr",
                        FeatureUnion(
                            [
                                ("orig", "passthrough"),
                                ("lda", make_group_oof_lda(n_splits=5, random_state=RANDOM_STATE)),
                            ]
                        ),
                    ),
                    ("classifier", clone(clf)),
                ]
            ),
        ),
        (
            f"{model_name} + Orig+PCA+OOF-LDA",
            Pipeline(
                [
                    ("preprocessor", clone(pre)),
                    (
                        "dr",
                        FeatureUnion(
                            [
                                ("orig", "passthrough"),
                                ("pca", PCA(n_components=10, random_state=RANDOM_STATE)),
                                ("lda", make_group_oof_lda(n_splits=5, random_state=RANDOM_STATE)),
                            ]
                        ),
                    ),
                    ("classifier", clone(clf)),
                ]
            ),
        ),
    ]


# ==================== SCORES & METRICS ====================


def get_scores_and_preds(model, X):
    # supports predict_proba (HGB/RF/LR/NN/LGBM) and decision_function (SVM)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
        preds = (scores >= 0.5).astype(int)
    else:
        scores = model.decision_function(X)
        preds = (scores >= 0.0).astype(int)
    return scores, preds


def get_metrics(y_true, scores, preds):
    return {
        "Acc": float(accuracy_score(y_true, preds)),
        "Prec": float(precision_score(y_true, preds, zero_division=0)),
        "Rec": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "AUC": float(roc_auc_score(y_true, scores)),
        "PR-AUC": float(average_precision_score(y_true, scores)),
    }


# ==================== CV-ONLY EVALUATION (STAGES 1-3) ====================


def evaluate_model_cv(stage, name, model, X_train, y_train, groups_train, splits):
    start = time.perf_counter()

    oof_scores = np.zeros(len(X_train), dtype=float)
    oof_preds = np.zeros(len(X_train), dtype=int)
    train_aucs = []
    val_aucs = []

    for tr_idx, val_idx in splits:
        X_tr, y_tr, g_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx], groups_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

        fold_model = clone(model)
        fit_pipeline_with_groups(fold_model, X_tr, y_tr, g_tr)

        tr_s, _ = get_scores_and_preds(fold_model, X_tr)
        va_s, va_p = get_scores_and_preds(fold_model, X_va)

        train_aucs.append(roc_auc_score(y_tr, tr_s))
        val_aucs.append(roc_auc_score(y_va, va_s))
        oof_scores[val_idx] = va_s
        oof_preds[val_idx] = va_p

    elapsed = time.perf_counter() - start
    cv_m = get_metrics(y_train, oof_scores, oof_preds)

    train_auc = float(np.mean(train_aucs))
    cv_auc = float(np.mean(val_aucs))
    gap_pp = (train_auc - cv_auc) * 100.0

    row = {
        "Stage": stage,
        "Model": name,
        "Train AUC": train_auc,
        "CV AUC": cv_auc,
        "Gap (pp)": gap_pp,
        "CV PR-AUC": cv_m["PR-AUC"],
        "CV Acc": cv_m["Acc"],
        "CV Prec": cv_m["Prec"],
        "CV Rec": cv_m["Rec"],
        "CV F1": cv_m["F1"],
        "Time (s)": elapsed,
    }

    print(
        f"  {name:34s} | CV AUC={cv_auc:.4f} (Gap={gap_pp:+.2f}pp) | "
        f"CV Acc={cv_m['Acc']:.4f} | CV F1={cv_m['F1']:.4f} | {elapsed:.1f}s"
    )
    return row, oof_scores


# ==================== STACKING EVALUATION (NESTED GROUP CV ONLY) ====================


def build_meta_pipeline(class_weight="balanced"):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    class_weight=class_weight,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def evaluate_nested_stacking_cv(
    name,
    base_names,
    model_registry,
    nested_cache,
    X_train,
    y_train,
    groups_train,
    outer_splits,
    inner_n_splits=3,
    class_weight="balanced",
):
    start = time.perf_counter()
    meta = build_meta_pipeline(class_weight=class_weight)

    # strict nested outer cv (outer_val unseen by base models & meta)
    nested_oof = np.zeros(len(X_train), dtype=float)
    train_aucs = []
    val_aucs = []

    for outer_i, (otr_idx, ova_idx) in enumerate(outer_splits):
        X_otr, y_otr, g_otr = (
            X_train.iloc[otr_idx],
            y_train.iloc[otr_idx],
            groups_train.iloc[otr_idx],
        )
        X_ova, y_ova, g_ova = (
            X_train.iloc[ova_idx],
            y_train.iloc[ova_idx],
            groups_train.iloc[ova_idx],
        )
        assert len(set(g_otr) & set(g_ova)) == 0

        inner_cv = StratifiedGroupKFold(
            n_splits=inner_n_splits, shuffle=True, random_state=RANDOM_STATE
        )
        inner_splits = list(inner_cv.split(X_otr, y_otr, g_otr))

        inner_oof_df = pd.DataFrame(index=X_otr.index)
        outer_tr_df = pd.DataFrame(index=X_otr.index)
        outer_va_df = pd.DataFrame(index=X_ova.index)

        for k in base_names:
            cache_key = (outer_i, k)
            if cache_key not in nested_cache:
                base_m = model_registry[k]

                # inner oof inside outer_train only
                in_oof = np.zeros(len(X_otr), dtype=float)
                for itr, iva in inner_splits:
                    m_in = clone(base_m)
                    fit_pipeline_with_groups(
                        m_in, X_otr.iloc[itr], y_otr.iloc[itr], g_otr.iloc[itr]
                    )
                    in_oof[iva], _ = get_scores_and_preds(m_in, X_otr.iloc[iva])

                # base fit on outer_train -> score outer_train & outer_val
                m_out = clone(base_m)
                fit_pipeline_with_groups(m_out, X_otr, y_otr, g_otr)
                tr_s, _ = get_scores_and_preds(m_out, X_otr)
                va_s, _ = get_scores_and_preds(m_out, X_ova)
                nested_cache[cache_key] = (in_oof, tr_s, va_s)

            in_oof, tr_s, va_s = nested_cache[cache_key]
            inner_oof_df[k] = in_oof
            outer_tr_df[k] = tr_s
            outer_va_df[k] = va_s

        m_meta = clone(meta)
        m_meta.fit(inner_oof_df, y_otr)
        tr_p = m_meta.predict_proba(outer_tr_df)[:, 1]
        va_p = m_meta.predict_proba(outer_va_df)[:, 1]

        train_aucs.append(roc_auc_score(y_otr, tr_p))
        val_aucs.append(roc_auc_score(y_ova, va_p))
        nested_oof[ova_idx] = va_p

    elapsed = time.perf_counter() - start
    cv_m = get_metrics(y_train, nested_oof, (nested_oof >= 0.5).astype(int))
    train_auc = float(np.mean(train_aucs))
    cv_auc = float(np.mean(val_aucs))
    gap_pp = (train_auc - cv_auc) * 100.0

    row = {
        "Stage": "4. Stacking",
        "Model": name,
        "Train AUC": train_auc,
        "CV AUC": cv_auc,
        "Gap (pp)": gap_pp,
        "CV PR-AUC": cv_m["PR-AUC"],
        "CV Acc": cv_m["Acc"],
        "CV Prec": cv_m["Prec"],
        "CV Rec": cv_m["Rec"],
        "CV F1": cv_m["F1"],
        "Time (s)": elapsed,
    }

    print(
        f"  {name:34s} | Nested CV AUC={cv_auc:.4f} (Gap={gap_pp:+.2f}pp) | "
        f"CV Acc={cv_m['Acc']:.4f} | CV F1={cv_m['F1']:.4f} | {elapsed:.1f}s"
    )
    return row


# ==================== FINAL HOLDOUT EVALUATION (STAGE 5 ONLY) ====================


def evaluate_selected_on_holdout(
    selected_name,
    model_registry,
    stacking_registry,
    oof_store,
    X_train,
    y_train,
    groups_train,
    X_test,
    y_test,
):
    if selected_name in stacking_registry:
        base_names, cw = stacking_registry[selected_name]
        full_oof_df = pd.DataFrame({k: oof_store[k] for k in base_names}, index=X_train.index)
        full_test_df = pd.DataFrame(index=X_test.index)

        for k in base_names:
            m = clone(model_registry[k])
            fit_pipeline_with_groups(m, X_train, y_train, groups_train)
            full_test_df[k], _ = get_scores_and_preds(m, X_test)

        meta = build_meta_pipeline(class_weight=cw)
        meta.fit(full_oof_df, y_train)
        scores = meta.predict_proba(full_test_df)[:, 1]
        preds = (scores >= 0.5).astype(int)
    else:
        m = clone(model_registry[selected_name])
        fit_pipeline_with_groups(m, X_train, y_train, groups_train)
        scores, preds = get_scores_and_preds(m, X_test)

    metrics = get_metrics(y_test, scores, preds)
    cm = confusion_matrix(y_test, preds)
    metrics.update(
        {"TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1])}
    )
    return metrics


# ==================== MAIN PIPELINE ====================


def main():
    parser = argparse.ArgumentParser(
        description="All Classification Models Pipeline (CV Selection -> Final Holdout)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", "hgb", "rf", "lr", "svm", "nn", "lgbm"],
        help="Models to run (default: all)",
    )
    args = parser.parse_args()

    selected = (
        {"hgb", "rf", "lr", "svm", "nn", "lgbm"} if "all" in args.models else set(args.models)
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 95)
    print("HOTEL CANCELLATION CLASSIFICATION - ALL MODELS (CV SELECTION -> FINAL HOLDOUT)")
    print("=" * 95)

    if "nn" in selected and not TORCH_AVAILABLE:
        print("\n[Note] PyTorch (torch) is not installed in this Python -> skipping NN.")
        selected.discard("nn")
    elif "nn" in selected:
        print(f"\nPyTorch NN enabled on device: {NN_DEVICE}")

    # load & split data
    df = MakeClassificationCSV(include_additional=True)
    group_features = [
        col for col in df.columns if col != "IsCanceled" and col not in ADDITIONAL_FEATURES
    ]
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_data(
        df, group_features=group_features
    )

    # cv folds
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(X_train, y_train, groups_train))

    # PCA explained-variance analysis on scaled numerical features (X_train only)
    run_pca_explained_variance_analysis(X_train, out_dir=OUTPUT_DIR)

    all_rows = []
    model_registry = {}
    stacking_registry = {}
    oof_store = {}

    # ==================== 1. BASELINE MODELS (CV ONLY) ====================
    print("\n" + "=" * 95)
    print("STAGE 1: BASELINE MODELS (CV ONLY)")
    print("=" * 95)

    baseline_models = []
    if "hgb" in selected:
        baseline_models.append(("HGB Baseline", build_hgb(HGB_FEATURES, class_weight="balanced")))
    if "rf" in selected:
        baseline_models.append(("RF Baseline", build_rf(RF_FEATURES, class_weight="balanced")))
    if "lr" in selected:
        baseline_models.append(
            ("LR Baseline", build_tuned_lr(LR_FEATURES, params=LR_BASELINE_PARAMS.copy()))
        )
    if "svm" in selected:
        baseline_models.append(
            (
                "SVM Baseline",
                build_svm(
                    selected_features=SVM_FEATURES, C=1.0, gamma="scale", class_weight="balanced"
                ),
            )
        )
    if "nn" in selected and TORCH_AVAILABLE:
        baseline_models.append(
            (
                "NN Baseline",
                build_tuned_nn(
                    selected_features=NN_FEATURES,
                    params=NN_BASELINE_PARAMS.copy(),
                    device=NN_DEVICE,
                    verbose=False,
                ),
            )
        )

    for name, model in baseline_models:
        row, oof_s = evaluate_model_cv(
            "1. Baseline", name, model, X_train, y_train, groups_train, splits
        )
        all_rows.append(row)
        model_registry[name] = model
        oof_store[name] = oof_s

    # ==================== 2. TUNED MODELS (CV ONLY) ====================
    print("\n" + "=" * 95)
    print("STAGE 2: TUNED MODELS (LATEST FINAL PARAMS, CV ONLY)")
    print("=" * 95)

    tuned_for_dr = []
    tuned_models = []
    if "hgb" in selected:
        m = ("HGB Tuned", build_final_hgb())
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "rf" in selected:
        m = ("RF Tuned", build_final_rf())
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "lr" in selected:
        m = ("LR Tuned", build_final_lr())
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "svm" in selected:
        m = ("SVM Tuned", build_final_svm())
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "nn" in selected and TORCH_AVAILABLE:
        m = ("NN Tuned", build_final_nn(device=NN_DEVICE, verbose=False))
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "lgbm" in selected:
        tuned_models.append(("LightGBM Tuned", build_final_lgbm()))

    for name, model in tuned_models:
        row, oof_s = evaluate_model_cv(
            "2. Tuned", name, model, X_train, y_train, groups_train, splits
        )
        all_rows.append(row)
        model_registry[name] = model
        oof_store[name] = oof_s

    # ==================== 3. PCA & LDA COMBINATIONS (CV ONLY) ====================
    print("\n" + "=" * 95)
    print("STAGE 3: PCA & LDA COMBINATIONS (NUM-PCA, FULL-PCA, LDA, GROUP-OOF-LDA, CV ONLY)")
    print("=" * 95)

    for base_name, base_pipe in tuned_for_dr:
        print(f"\n--- {base_name} ---")
        for dr_name, dr_pipe in add_dr_variants(base_name, base_pipe):
            row, oof_s = evaluate_model_cv(
                "3. PCA/LDA", dr_name, dr_pipe, X_train, y_train, groups_train, splits
            )
            all_rows.append(row)
            model_registry[dr_name] = dr_pipe
            oof_store[dr_name] = oof_s

    # ==================== 4. STACKING MODELS (NESTED GROUP CV ONLY) ====================
    base_avail = [n for n, _ in baseline_models]
    tuned_core = [
        n
        for n in ["HGB Tuned", "RF Tuned + Orig+OOF-LDA", "SVM Tuned", "NN Tuned"]
        if n in oof_store
    ]
    tuned_plus_lgbm = [
        n
        for n in ["HGB Tuned", "RF Tuned + Orig+OOF-LDA", "SVM Tuned", "NN Tuned", "LightGBM Tuned"]
        if n in oof_store
    ]

    stacking_configs = []
    if len(base_avail) >= 2:
        stacking_configs.append(("Stacking: All Baseline (bal)", base_avail, "balanced"))
    if len(tuned_core) >= 2:
        stacking_configs.append(("Stacking: Tuned Core (bal)", tuned_core, "balanced"))
    if len(tuned_plus_lgbm) >= 2 and "LightGBM Tuned" in oof_store:
        stacking_configs.append(("Stacking: Tuned+LGBM (bal)", tuned_plus_lgbm, "balanced"))
        stacking_configs.append(("Stacking: Tuned+LGBM (unw)", tuned_plus_lgbm, None))

    if stacking_configs:
        print("\n" + "=" * 95)
        print("STAGE 4: STACKING MODELS (STRICT NESTED GROUP-AWARE CV ONLY)")
        print("=" * 95)
        nested_cache = {}
        for s_name, members, cw in stacking_configs:
            stacking_registry[s_name] = (members, cw)
            row = evaluate_nested_stacking_cv(
                s_name,
                members,
                model_registry,
                nested_cache,
                X_train,
                y_train,
                groups_train,
                splits,
                inner_n_splits=N_SPLITS,
                class_weight=cw,
            )
            all_rows.append(row)

    # ==================== CV RANKING & MODEL SELECTION ====================
    cv_df = pd.DataFrame(all_rows).sort_values("CV AUC", ascending=False).reset_index(drop=True)

    tag = "_".join(sorted(selected)) if "all" not in args.models else "all_models"
    cv_csv_path = OUTPUT_DIR / f"{tag}_cv_comparison.csv"
    cv_df.to_csv(cv_csv_path, index=False)

    print("\n" + "=" * 118)
    print("CV COMPARISON TABLE (ALL SELECTION DONE STRICTLY ON X_TRAIN CV)")
    print("=" * 118)
    print(cv_df.round(4).to_string(index=False))

    # select final candidates stric
    # tly from CV (best <= 2pp gap + best overall CV AUC)
    low_gap_df = cv_df[cv_df["Gap (pp)"] <= MAX_GAP_PP]
    best_low_gap = low_gap_df.iloc[0]["Model"] if not low_gap_df.empty else cv_df.iloc[0]["Model"]
    best_overall = cv_df.iloc[0]["Model"]

    final_candidates = [best_low_gap]
    if best_overall != best_low_gap:
        final_candidates.append(best_overall)

    # ==================== 5. FINAL HOLDOUT EVALUATION (SELECTED ONLY) ====================
    print("\n" + "=" * 95)
    print("STAGE 5: FINAL HOLDOUT EVALUATION (SELECTED MODELS ONLY — HELD-OUT X_TEST)")
    print("=" * 95)

    holdout_rows = []
    for cand_name in final_candidates:
        cv_row = cv_df[cv_df["Model"] == cand_name].iloc[0]
        hm = evaluate_selected_on_holdout(
            cand_name,
            model_registry,
            stacking_registry,
            oof_store,
            X_train,
            y_train,
            groups_train,
            X_test,
            y_test,
        )
        holdout_rows.append(
            {
                "Selected Model": cand_name,
                "Selection Rule": f"Best CV AUC (Gap <= {MAX_GAP_PP:.1f}pp)"
                if cand_name == best_low_gap
                else "Best Overall CV AUC",
                "CV AUC": cv_row["CV AUC"],
                "CV Gap (pp)": cv_row["Gap (pp)"],
                "Holdout AUC": hm["AUC"],
                "Holdout PR-AUC": hm["PR-AUC"],
                "Holdout Acc": hm["Acc"],
                "Holdout Prec": hm["Prec"],
                "Holdout Rec": hm["Rec"],
                "Holdout F1": hm["F1"],
                "TN": hm["TN"],
                "FP": hm["FP"],
                "FN": hm["FN"],
                "TP": hm["TP"],
            }
        )
        print(
            f"  {cand_name:34s} | CV AUC={cv_row['CV AUC']:.4f} (Gap={cv_row['Gap (pp)']:+.2f}pp) | "
            f"Holdout AUC={hm['AUC']:.4f} | PR-AUC={hm['PR-AUC']:.4f} | "
            f"Acc={hm['Acc']:.4f} | F1={hm['F1']:.4f} | CM=[{hm['TN']},{hm['FP']};{hm['FN']},{hm['TP']}]"
        )

    holdout_df = pd.DataFrame(holdout_rows)
    holdout_csv_path = OUTPUT_DIR / f"{tag}_final_holdout.csv"
    holdout_df.to_csv(holdout_csv_path, index=False)

    print(f"\nSaved CV table:       {cv_csv_path}")
    print(f"Saved Holdout table:  {holdout_csv_path}")
    print(f"Saved PCA analysis:   {OUTPUT_DIR / 'pca_numerical_explained_variance.csv'}")
    print(f"Saved PCA plot:       {OUTPUT_DIR / 'pca_numerical_explained_variance.png'}")

    return cv_df, holdout_df


if __name__ == "__main__":
    main()
