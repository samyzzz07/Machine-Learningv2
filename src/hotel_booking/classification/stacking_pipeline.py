"""
Finalized Stacking Classifier with Strict Nested Group-Aware Cross-Validation.

Eliminates stacking CV leakage completely:
  - Outer CV: StratifiedGroupKFold(n_splits=3) on X_train (outer_train / outer_val)
  - Inner CV: StratifiedGroupKFold(n_splits=3) STRICTLY inside outer_train
    to generate inner OOF predictions for the meta-model -> outer_val is 100% unseen
    by BOTH base models and the meta-model.
  - Reports the true end-to-end Stacking Train AUC, Nested CV AUC, Overfitting Gap,
    and single evaluation on the untouched Test set.

Uses your latest finalized models:
  - Baseline Balanced: HGB_Baseline + RF_Baseline + LR_Baseline
  - Tuned Balanced:    build_final_hgb() + build_final_rf() + build_final_lr()

Run interactively:
    python src/hotel_booking/classification/stacking_pipeline.py
Or pick a mode directly:
    python src/hotel_booking/classification/stacking_pipeline.py --mode baseline
    python src/hotel_booking/classification/stacking_pipeline.py --mode tuned
    python src/hotel_booking/classification/stacking_pipeline.py --mode both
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

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
    RF_FEATURES,
    build_hgb,
    build_rf,
)
from hotel_booking.classification.preprocessing import (
    ADDITIONAL_FEATURES,
    MakeClassificationCSV,
)
from hotel_booking.classification.rf_tuned import build_final_rf

# ==================== CONFIGURATION ====================

RESULTS_DIR = ROOT / "outputs/results/stacking"
ARTIFACTS_DIR = ROOT / "artifacts/classification_stacking"

OUTER_SPLITS = 3
INNER_SPLITS = 3
RANDOM_STATE = 42


# ==================== BASE MODEL SETS ====================


def get_baseline_models():
    return {
        "HGB_Baseline": build_hgb(HGB_FEATURES, class_weight="balanced"),
        "RF_Baseline": build_rf(RF_FEATURES, class_weight="balanced"),
        "LR_Baseline": build_tuned_lr(LR_FEATURES, params=LR_BASELINE_PARAMS.copy()),
    }


def get_tuned_models():
    return {
        "HGB_Tuned": build_final_hgb(),
        "RF_Tuned": build_final_rf(),
        "LR_Tuned": build_final_lr(),
    }


# ==================== HELPERS ====================


def get_scores_and_preds(model, X):
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
        preds = (scores >= 0.5).astype(int)
    else:
        scores = model.decision_function(X)
        preds = (scores >= 0.0).astype(int)
    return scores, preds


def compute_metrics(y_true, scores, preds=None):
    if preds is None:
        preds = (scores >= 0.5).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, scores)),
        "PR-AUC": float(average_precision_score(y_true, scores)),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    }


def build_meta_model(class_weight="balanced"):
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


# ==================== REUSABLE STACKING WRAPPER ====================


class SimpleStackingModel:
    """Saveable wrapper holding fitted base models + fitted meta-model."""

    def __init__(self, suite_name, fitted_base_models, meta_model):
        self.suite_name = suite_name
        self.fitted_base_models = fitted_base_models
        self.meta_model = meta_model
        self.base_names = list(fitted_base_models.keys())

    def predict_proba(self, X):
        meta_features = pd.DataFrame(
            {
                name: get_scores_and_preds(model, X)[0]
                for name, model in self.fitted_base_models.items()
            },
            index=X.index,
        )
        return self.meta_model.predict_proba(meta_features)

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)


# ==================== NESTED GROUP-AWARE STACKING CV ====================


def run_nested_balanced_stacking(
    suite_name, base_models, X_train, y_train, groups_train, X_test, y_test, outer_splits
):
    print("\n" + "=" * 80)
    print(f"NESTED GROUP-AWARE STACKING SUITE: {suite_name.upper()}")
    print("=" * 80)

    t_start = time.perf_counter()
    model_names = list(base_models.keys())

    # Outer CV containers
    nested_stack_oof = np.zeros(len(X_train), dtype=float)
    stack_train_aucs = []
    stack_val_aucs = []

    base_oof_scores = {n: np.zeros(len(X_train), dtype=float) for n in model_names}
    base_oof_preds = {n: np.zeros(len(X_train), dtype=int) for n in model_names}
    base_train_aucs = {n: [] for n in model_names}
    base_val_aucs = {n: [] for n in model_names}

    # ---------- 1. STRICT NESTED OUTER CV ----------
    for outer_i, (otr_idx, ova_idx) in enumerate(outer_splits, start=1):
        print(f"\nOuter Fold {outer_i}/{len(outer_splits)} (inner {INNER_SPLITS}-fold group CV)...")

        X_otr = X_train.iloc[otr_idx]
        y_otr = y_train.iloc[otr_idx]
        g_otr = groups_train.iloc[otr_idx]
        X_ova = X_train.iloc[ova_idx]
        y_ova = y_train.iloc[ova_idx]
        g_ova = groups_train.iloc[ova_idx]

        # Guarantee zero group overlap between outer train and outer val
        assert len(set(g_otr) & set(g_ova)) == 0, "Outer group leakage detected!"

        inner_cv = StratifiedGroupKFold(
            n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE
        )
        inner_splits = list(inner_cv.split(X_otr, y_otr, g_otr))

        inner_oof_df = pd.DataFrame(index=X_otr.index)
        outer_tr_meta_df = pd.DataFrame(index=X_otr.index)
        outer_va_meta_df = pd.DataFrame(index=X_ova.index)

        for name, base_model in base_models.items():
            # Inner OOF strictly inside outer_train (outer_val is NEVER touched!)
            in_oof = np.zeros(len(X_otr), dtype=float)
            for itr_idx, iva_idx in inner_splits:
                assert len(set(g_otr.iloc[itr_idx]) & set(g_otr.iloc[iva_idx])) == 0
                in_m = clone(base_model)
                in_m.fit(X_otr.iloc[itr_idx], y_otr.iloc[itr_idx])
                in_oof[iva_idx], _ = get_scores_and_preds(in_m, X_otr.iloc[iva_idx])

            inner_oof_df[name] = in_oof

            # Fit base model once on full outer_train -> predict outer_train & outer_val
            out_m = clone(base_model)
            out_m.fit(X_otr, y_otr)

            tr_s, _ = get_scores_and_preds(out_m, X_otr)
            va_s, va_p = get_scores_and_preds(out_m, X_ova)

            outer_tr_meta_df[name] = tr_s
            outer_va_meta_df[name] = va_s

            base_oof_scores[name][ova_idx] = va_s
            base_oof_preds[name][ova_idx] = va_p
            base_train_aucs[name].append(roc_auc_score(y_otr, tr_s))
            base_val_aucs[name].append(roc_auc_score(y_ova, va_s))

        # Fit meta-model strictly on inner OOF predictions (100% blind to outer_val!)
        meta_fold = build_meta_model(class_weight="balanced")
        meta_fold.fit(inner_oof_df, y_otr)

        stack_tr_p = meta_fold.predict_proba(outer_tr_meta_df)[:, 1]
        stack_va_p = meta_fold.predict_proba(outer_va_meta_df)[:, 1]

        nested_stack_oof[ova_idx] = stack_va_p
        stack_train_aucs.append(roc_auc_score(y_otr, stack_tr_p))
        stack_val_aucs.append(roc_auc_score(y_ova, stack_va_p))
        print(
            f"  Outer Fold {outer_i} Stacking -> "
            f"Train AUC={stack_train_aucs[-1]:.4f} | Val AUC={stack_val_aucs[-1]:.4f}"
        )

    # ---------- 2. FINAL FIT ON FULL X_TRAIN -> SINGLE EVAL ON UNTOUCHED X_TEST ----------
    # Reuse the clean outer OOF scores of base models (all from X_train only) to train final meta-model
    full_oof_df = pd.DataFrame({n: base_oof_scores[n] for n in model_names}, index=X_train.index)
    final_meta = build_meta_model(class_weight="balanced")
    final_meta.fit(full_oof_df, y_train)

    fitted_base_models = {}
    base_test_scores = {}
    base_test_preds = {}
    for name, base_model in base_models.items():
        m = clone(base_model)
        m.fit(X_train, y_train)
        fitted_base_models[name] = m
        base_test_scores[name], base_test_preds[name] = get_scores_and_preds(m, X_test)

    stacking_model = SimpleStackingModel(suite_name, fitted_base_models, final_meta)
    stack_test_probs = stacking_model.predict_proba(X_test)[:, 1]

    stack_cv_m = compute_metrics(y_train, nested_stack_oof)
    stack_cv_m["Train AUC"] = float(np.mean(stack_train_aucs))
    stack_cv_m["Val AUC Mean"] = float(np.mean(stack_val_aucs))
    stack_cv_m["Gap (pp)"] = (stack_cv_m["Train AUC"] - stack_cv_m["Val AUC Mean"]) * 100.0

    stack_test_m = compute_metrics(y_test, stack_test_probs)

    coefs = final_meta.named_steps["clf"].coef_[0]
    weights = {n: round(float(w), 4) for n, w in zip(model_names, coefs)}
    elapsed = time.perf_counter() - t_start
    print(
        f"\n[{suite_name}] Final Meta-Model Weights (scaled): {weights} | Total time: {elapsed:.1f}s"
    )

    # Collect comparison rows
    rows = []
    for name in model_names:
        tr_auc = float(np.mean(base_train_aucs[name]))
        cv_auc = float(np.mean(base_val_aucs[name]))
        test_m = compute_metrics(y_test, base_test_scores[name], base_test_preds[name])
        rows.append(
            {
                "Suite": suite_name,
                "Model": f"Base: {name}",
                "Train AUC": tr_auc,
                "Nested CV AUC": cv_auc,
                "Gap (pp)": (tr_auc - cv_auc) * 100.0,
                "Test ROC-AUC": test_m["ROC-AUC"],
                "Test PR-AUC": test_m["PR-AUC"],
                "Test Acc": test_m["Accuracy"],
                "Test Prec": test_m["Precision"],
                "Test Rec": test_m["Recall"],
                "Test F1": test_m["F1"],
            }
        )

    rows.append(
        {
            "Suite": suite_name,
            "Model": f"Stacking: {suite_name}",
            "Train AUC": stack_cv_m["Train AUC"],
            "Nested CV AUC": stack_cv_m["Val AUC Mean"],
            "Gap (pp)": stack_cv_m["Gap (pp)"],
            "Test ROC-AUC": stack_test_m["ROC-AUC"],
            "Test PR-AUC": stack_test_m["PR-AUC"],
            "Test Acc": stack_test_m["Accuracy"],
            "Test Prec": stack_test_m["Precision"],
            "Test Rec": stack_test_m["Recall"],
            "Test F1": stack_test_m["F1"],
        }
    )

    return {
        "suite": suite_name,
        "model": stacking_model,
        "weights": weights,
        "cv_metrics": stack_cv_m,
        "test_metrics": stack_test_m,
        "rows": rows,
    }


# ==================== MENU CHOICE ====================


def ask_user_mode():
    print("\nChoose Balanced Stacking Mode (Nested Group-Aware CV):")
    print("  1) Baseline Balanced Stacking  (HGB + RF + LR baseline)")
    print("  2) Tuned Balanced Stacking     (HGB + RF + LR latest tuned)")
    print("  3) Both                        (Compare & select best by Nested CV ROC-AUC)")

    while True:
        choice = input("\nEnter 1, 2, or 3: ").strip().lower()
        if choice in ("1", "baseline"):
            return "baseline"
        if choice in ("2", "tuned"):
            return "tuned"
        if choice in ("3", "both"):
            return "both"
        print("Invalid choice. Please enter 1, 2, or 3.")


# ==================== MAIN ====================


def main():
    parser = argparse.ArgumentParser(description="Nested Group-Aware Balanced Stacking")
    parser.add_argument(
        "--mode",
        choices=["baseline", "tuned", "both"],
        default=None,
        help="Choose 'baseline', 'tuned', or 'both'. If omitted, asks interactively.",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("FINALIZED BALANCED STACKING (STRICT NESTED GROUP-AWARE CV)")
    print("=" * 80)

    mode = args.mode if args.mode is not None else ask_user_mode()
    print(f"\nSelected mode: {mode.upper()}")

    # Load dataset & exact original split
    df = MakeClassificationCSV(include_additional=True)
    group_features = [
        col for col in df.columns if col != "IsCanceled" and col not in ADDITIONAL_FEATURES
    ]
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_data(
        df, group_features=group_features
    )

    outer_cv = StratifiedGroupKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(X_train, y_train, groups_train))

    suites = []
    if mode in ("baseline", "both"):
        suites.append(
            run_nested_balanced_stacking(
                "Baseline Balanced",
                get_baseline_models(),
                X_train,
                y_train,
                groups_train,
                X_test,
                y_test,
                outer_splits,
            )
        )
    if mode in ("tuned", "both"):
        suites.append(
            run_nested_balanced_stacking(
                "Tuned Balanced",
                get_tuned_models(),
                X_train,
                y_train,
                groups_train,
                X_test,
                y_test,
                outer_splits,
            )
        )

    all_rows = [row for s in suites for row in s["rows"]]
    results_df = (
        pd.DataFrame(all_rows).sort_values("Nested CV AUC", ascending=False).reset_index(drop=True)
    )

    print("\n" + "=" * 120)
    print("FINAL COMPARISON TABLE (RANKED BY STRICT NESTED CV ROC-AUC)")
    print("=" * 120)
    print(results_df.round(4).to_string(index=False))

    best_suite = max(suites, key=lambda s: s["cv_metrics"]["Val AUC Mean"])
    cm_cv = best_suite["cv_metrics"]
    tm = best_suite["test_metrics"]

    print("\n" + "=" * 80)
    print(f"SELECTED BEST STACKING MODEL (BY NESTED CV ROC-AUC): {best_suite['suite']}")
    print("=" * 80)
    print(f"  Train AUC:      {cm_cv['Train AUC']:.4f}")
    print(
        f"  Nested CV AUC:  {cm_cv['Val AUC Mean']:.4f}  (End-to-End Gap: {cm_cv['Gap (pp)']:+.2f}pp)"
    )
    print(f"  Test ROC-AUC:   {tm['ROC-AUC']:.4f}")
    print(f"  Test PR-AUC:    {tm['PR-AUC']:.4f}")
    print(f"  Test Acc:       {tm['Accuracy']:.4f}")
    print(
        f"  Test Prec:      {tm['Precision']:.4f}  |  Test Rec: {tm['Recall']:.4f}  |  Test F1: {tm['F1']:.4f}"
    )
    print(f"  Confusion Matrix -> TN={tm['TN']}, FP={tm['FP']}, FN={tm['FN']}, TP={tm['TP']}")
    print(f"  Meta Weights:   {best_suite['weights']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / f"nested_balanced_stacking_{mode}.csv"
    results_df.to_csv(csv_path, index=False)

    for s in suites:
        slug = s["suite"].lower().replace(" ", "_")
        joblib.dump(s["model"], ARTIFACTS_DIR / f"nested_stacking_{slug}.joblib")

    best_model_path = ARTIFACTS_DIR / "best_nested_stacking_model.joblib"
    joblib.dump(best_suite["model"], best_model_path)

    summary_json = {
        "cv_strategy": f"Nested StratifiedGroupKFold ({OUTER_SPLITS} outer x {INNER_SPLITS} inner)",
        "selection_metric": "Nested CV ROC-AUC",
        "selected_stacking_model": best_suite["suite"],
        "meta_weights": best_suite["weights"],
        "cv_metrics": cm_cv,
        "test_metrics": tm,
        "artifact_path": str(best_model_path),
    }
    json_path = RESULTS_DIR / f"best_nested_stacking_summary_{mode}.json"
    json_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Verify reloaded artifact matches exact Test ROC-AUC
    reloaded = joblib.load(best_model_path)
    reloaded_auc = roc_auc_score(y_test, reloaded.predict_proba(X_test)[:, 1])
    assert abs(reloaded_auc - tm["ROC-AUC"]) < 1e-12, "Reloaded model mismatch!"

    print(f"\nSaved comparison CSV:  {csv_path}")
    print(f"Saved summary JSON:    {json_path}")
    print(
        f"Saved best model:      {best_model_path} (verified reload Test ROC-AUC = {reloaded_auc:.4f})"
    )


if __name__ == "__main__":
    main()
