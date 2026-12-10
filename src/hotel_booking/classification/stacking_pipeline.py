"""
Finalized Leak-Free Stacking Classifier (Balanced Baseline vs. Balanced Tuned).

- Suite 1: All Baseline Balanced (HGB_Baseline + RF_Baseline + LR_Baseline -> Balanced Meta-Model)
- Suite 2: All Tuned Balanced    (HGB_Tuned    + RF_Tuned    + LR_Tuned    -> Balanced Meta-Model)
- Primary Selection Metric: ROC-AUC (selected strictly on CV ROC-AUC, then verified on untouched Test set)
- Saves the best finalized stacking pipeline with joblib (ready for inference without retraining).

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
from sklearn.ensemble import RandomForestClassifier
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

from hotel_booking.classification.data_split import split_data
from hotel_booking.classification.hgb_tuned import build_final_hgb
from hotel_booking.classification.lr_tuned import (
    LR_BASELINE_PARAMS,
    build_tuned_lr,
)
from hotel_booking.classification.models import (
    HGB_FEATURES,
    LR_FEATURES,
    RF_FEATURES,
    build_hgb,
    build_rf,
    build_selected_preprocessor,
)
from hotel_booking.classification.preprocessing import (
    ADDITIONAL_FEATURES,
    MakeClassificationCSV,
)


# ==================== OUTPUT PATHS ====================

RESULTS_DIR = ROOT / "outputs/results/stacking"
ARTIFACTS_DIR = ROOT / "artifacts/classification_stacking"


# ==================== TUNED PARAMETERS ====================

BEST_LR_JSON = ROOT / "outputs/results/lr_optuna_14_features/best_lr_parameters.json"

LR_TUNED_PARAMS = {
    "C": 0.4011159336239931,
    "solver": "liblinear",
    "penalty": "l2",
    "l1_ratio": None,
}

# Tuned RF parameters (update if you run an RF Optuna study later)
RF_TUNED_PARAMS = {
    "n_estimators": 300,
    "max_depth": 25,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "bootstrap": True,
}


def load_lr_tuned_params():
    """Load saved Optuna LR parameters if available."""
    if BEST_LR_JSON.exists():
        data = json.loads(BEST_LR_JSON.read_text(encoding="utf-8"))
        return {
            "C": data["C"],
            "solver": data["solver"],
            "penalty": data["penalty"],
            "l1_ratio": data.get("l1_ratio"),
        }
    return LR_TUNED_PARAMS.copy()


def build_tuned_rf():
    """Tuned balanced Random Forest using RF_FEATURES."""
    preprocessor = build_selected_preprocessor(RF_FEATURES)
    model = RandomForestClassifier(
        **RF_TUNED_PARAMS,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])


# ==================== BASE MODEL SETS ====================

def get_baseline_models():
    """All 3 base models (balanced baseline defaults)."""
    return {
        "HGB_Baseline": build_hgb(HGB_FEATURES, class_weight="balanced"),
        "RF_Baseline": build_rf(RF_FEATURES, class_weight="balanced"),
        "LR_Baseline": build_tuned_lr(LR_FEATURES, params=LR_BASELINE_PARAMS),
    }


def get_tuned_models():
    """All 3 base models (balanced tuned)."""
    return {
        "HGB_Tuned": build_final_hgb(),
        "RF_Tuned": build_tuned_rf(),
        "LR_Tuned": build_tuned_lr(LR_FEATURES, params=load_lr_tuned_params()),
    }


# ==================== REUSABLE STACKING MODEL WRAPPER ====================

class SimpleStackingModel:
    """
    Clean, saveable wrapper holding the fitted base models + fitted meta-model.
    Can be saved with joblib and loaded later for inference without retraining.
    """

    def __init__(self, suite_name, fitted_base_models, meta_model):
        self.suite_name = suite_name
        self.fitted_base_models = fitted_base_models
        self.meta_model = meta_model
        self.base_names = list(fitted_base_models.keys())

    def predict_proba(self, X):
        meta_features = pd.DataFrame(
            {
                name: model.predict_proba(X)[:, 1]
                for name, model in self.fitted_base_models.items()
            },
            index=X.index,
        )
        return self.meta_model.predict_proba(meta_features)

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)


# ==================== METRICS ====================

def compute_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, probs)),
        "PR-AUC": float(average_precision_score(y_true, probs)),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    }


# ==================== TRAIN & EVALUATE ONE BALANCED STACKING SUITE ====================

def run_balanced_stacking(suite_name, base_models, X_train, y_train, X_test, y_test, splits):
    """
    1. Build leak-free OOF probabilities on X_train (StratifiedGroupKFold).
    2. Fit each base model once on full X_train.
    3. Train balanced LogisticRegression meta-model on OOF probabilities.
    4. Compute honest CV metrics + untouched Test metrics.
    """
    print("\n" + "=" * 75)
    print(f"STACKING SUITE: {suite_name.upper()}")
    print("=" * 75)

    oof_df = pd.DataFrame(index=X_train.index)
    test_df = pd.DataFrame(index=X_test.index)
    fitted_base_models = {}

    for name, model in base_models.items():
        print(f"\nTraining base model: {name} ...")
        start = time.perf_counter()

        oof_probs = np.zeros(len(X_train), dtype=float)
        for fold, (tr_idx, val_idx) in enumerate(splits, start=1):
            fold_model = clone(model)
            fold_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            oof_probs[val_idx] = fold_model.predict_proba(X_train.iloc[val_idx])[:, 1]
            print(f"  Fold {fold}/{len(splits)} done")

        oof_df[name] = oof_probs

        # Full fit on training set for final stacking inference & test evaluation
        full_model = clone(model)
        full_model.fit(X_train, y_train)
        fitted_base_models[name] = full_model
        test_df[name] = full_model.predict_proba(X_test)[:, 1]

        print(f"  Finished {name} in {time.perf_counter() - start:.1f}s")

    # Meta-model (balanced to match the balanced base models)
    meta_model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )

    # Honest CV evaluation of the meta-model on OOF predictions
    meta_oof_probs = np.zeros(len(oof_df), dtype=float)
    for tr_idx, val_idx in splits:
        m = clone(meta_model)
        m.fit(oof_df.iloc[tr_idx], y_train.iloc[tr_idx])
        meta_oof_probs[val_idx] = m.predict_proba(oof_df.iloc[val_idx])[:, 1]

    stack_cv = compute_metrics(y_train, meta_oof_probs)

    # Final meta-model trained on all OOF predictions
    meta_model.fit(oof_df, y_train)
    stacking_model = SimpleStackingModel(suite_name, fitted_base_models, meta_model)

    # Single evaluation on untouched test set
    test_probs = stacking_model.predict_proba(X_test)[:, 1]
    stack_test = compute_metrics(y_test, test_probs)

    weights = {col: round(float(w), 4) for col, w in zip(oof_df.columns, meta_model.coef_[0])}
    print(f"\n[{suite_name}] Meta-Model Learned Weights: {weights}")

    # Collect rows (base models + finalized balanced stacking model)
    rows = []
    for name in base_models:
        cv_m = compute_metrics(y_train, oof_df[name].values)
        test_m = compute_metrics(y_test, test_df[name].values)
        rows.append({
            "Suite": suite_name,
            "Model": f"Base: {name}",
            "CV ROC-AUC": cv_m["ROC-AUC"],
            "Test ROC-AUC": test_m["ROC-AUC"],
            "Test PR-AUC": test_m["PR-AUC"],
            "Test Acc": test_m["Accuracy"],
            "Test Prec": test_m["Precision"],
            "Test Rec": test_m["Recall"],
            "Test F1": test_m["F1"],
        })

    stack_row = {
        "Suite": suite_name,
        "Model": f"Stacking: {suite_name}",
        "CV ROC-AUC": stack_cv["ROC-AUC"],
        "Test ROC-AUC": stack_test["ROC-AUC"],
        "Test PR-AUC": stack_test["PR-AUC"],
        "Test Acc": stack_test["Accuracy"],
        "Test Prec": stack_test["Precision"],
        "Test Rec": stack_test["Recall"],
        "Test F1": stack_test["F1"],
    }
    rows.append(stack_row)

    summary = {
        "suite": suite_name,
        "model": stacking_model,
        "weights": weights,
        "cv_metrics": stack_cv,
        "test_metrics": stack_test,
        "rows": rows,
    }
    return summary


# ==================== MENU CHOICE ====================

def ask_user_mode():
    print("\nChoose Balanced Stacking Mode:")
    print("  1) Baseline Balanced Stacking  (HGB + RF + LR baseline)")
    print("  2) Tuned Balanced Stacking     (HGB + RF + LR tuned)")
    print("  3) Both                        (Compare & select best by ROC-AUC)")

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
    parser = argparse.ArgumentParser(description="Finalized Balanced Stacking (ROC-AUC Selection)")
    parser.add_argument(
        "--mode",
        choices=["baseline", "tuned", "both"],
        default=None,
        help="Choose 'baseline', 'tuned', or 'both'. If omitted, asks interactively.",
    )
    args = parser.parse_args()

    print("=" * 75)
    print("FINALIZED BALANCED STACKING PIPELINE (PRIMARY METRIC: ROC-AUC)")
    print("=" * 75)

    mode = args.mode if args.mode is not None else ask_user_mode()
    print(f"\nSelected mode: {mode.upper()}")

    # 1. Load dataset & exact original split
    df = MakeClassificationCSV(include_additional=True)
    group_features = [
        col for col in df.columns
        if col != "IsCanceled" and col not in ADDITIONAL_FEATURES
    ]
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_data(
        df, group_features=group_features
    )

    # 2. Same 3-fold StratifiedGroupKFold CV
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(cv.split(X_train, y_train, groups_train))

    # 3. Run selected suite(s)
    suites = []
    if mode in ("baseline", "both"):
        suites.append(
            run_balanced_stacking(
                "Baseline Balanced", get_baseline_models(), X_train, y_train, X_test, y_test, splits
            )
        )
    if mode in ("tuned", "both"):
        suites.append(
            run_balanced_stacking(
                "Tuned Balanced", get_tuned_models(), X_train, y_train, X_test, y_test, splits
            )
        )

    # 4. Combine table & rank by CV ROC-AUC (primary reference metric)
    all_rows = [row for s in suites for row in s["rows"]]
    results_df = pd.DataFrame(all_rows).sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 110)
    print("FINAL COMPARISON TABLE (RANKED BY CV ROC-AUC)")
    print("=" * 110)
    print(results_df.round(4).to_string(index=False))

    # 5. Select best stacking model strictly by CV ROC-AUC (never select using test set!)
    best_suite = max(suites, key=lambda s: s["cv_metrics"]["ROC-AUC"])
    tm = best_suite["test_metrics"]
    cm_cv = best_suite["cv_metrics"]

    print("\n" + "=" * 75)
    print(f"SELECTED BEST STACKING MODEL (BY CV ROC-AUC): {best_suite['suite']}")
    print("=" * 75)
    print(f"  CV ROC-AUC:   {cm_cv['ROC-AUC']:.4f}")
    print(f"  Test ROC-AUC: {tm['ROC-AUC']:.4f}")
    print(f"  Test PR-AUC:  {tm['PR-AUC']:.4f}")
    print(f"  Test Acc:     {tm['Accuracy']:.4f}")
    print(f"  Test Prec:    {tm['Precision']:.4f}")
    print(f"  Test Rec:     {tm['Recall']:.4f}")
    print(f"  Test F1:      {tm['F1']:.4f}")
    print(f"  Confusion Matrix -> TN={tm['TN']}, FP={tm['FP']}, FN={tm['FN']}, TP={tm['TP']}")
    print(f"  Meta Weights: {best_suite['weights']}")

    # 6. Save results table, metadata JSON, and finalized stacking artifact
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / f"final_balanced_stacking_{mode}.csv"
    results_df.to_csv(csv_path, index=False)

    # Save both finalized stacking artifacts + best model artifact
    for s in suites:
        slug = s["suite"].lower().replace(" ", "_")
        joblib.dump(s["model"], ARTIFACTS_DIR / f"stacking_{slug}.joblib")

    best_model_path = ARTIFACTS_DIR / "best_stacking_model.joblib"
    joblib.dump(best_suite["model"], best_model_path)

    summary_json = {
        "selection_metric": "CV ROC-AUC",
        "selected_stacking_model": best_suite["suite"],
        "meta_weights": best_suite["weights"],
        "cv_metrics": cm_cv,
        "test_metrics": tm,
        "artifact_path": str(best_model_path),
    }
    json_path = RESULTS_DIR / f"best_stacking_summary_{mode}.json"
    json_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Quick sanity check: reload saved artifact and confirm predictions match
    reloaded = joblib.load(best_model_path)
    reloaded_auc = roc_auc_score(y_test, reloaded.predict_proba(X_test)[:, 1])
    assert abs(reloaded_auc - tm["ROC-AUC"]) < 1e-12, "Reloaded model mismatch!"

    print(f"\nSaved comparison CSV:  {csv_path}")
    print(f"Saved summary JSON:    {json_path}")
    print(f"Saved best model:      {best_model_path} (verified reload Test ROC-AUC = {reloaded_auc:.4f})")


if __name__ == "__main__":
    main()
