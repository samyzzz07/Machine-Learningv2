"""
Simple Try 2 Classification Pipeline (Side-by-Side Comparison with Original).

Run from the project root:
    python src/hotel_booking/classification_try2/main_pipeline_try2.py

Does NOT modify any original files or CSVs.
Uses the exact same train/test split as src/hotel_booking/classification/main_pipeline.py.
"""

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from hotel_booking.classification.hgb_tuned import build_final_hgb
from hotel_booking.classification.models import (
    HGB_FEATURES,
    LR_FEATURES,
    RF_FEATURES,
    build_hgb,
    build_lr,
    build_rf,
)
from hotel_booking.classification_try2.evaluate_try2 import evaluate_cv_and_test
from hotel_booking.classification_try2.models_try2 import (
    build_hgb_try2,
    build_lgbm_try2,
    build_lr_try2,
    build_rf_try2,
)
from hotel_booking.classification_try2.preprocessing_try2 import (
    ADDITIONAL_FEATURES,
    ORIGINAL_GROUP_COLUMNS,
    MakeClassificationTry2,
)


def main():
    print("=" * 60)
    print("HOTEL CANCELLATION CLASSIFICATION - ORIGINAL vs TRY 2")
    print("=" * 60)

    # Step 1: Prepare Try 2 dataset (read-only, includes ADR, DepositType, TotalOfSpecialRequests)
    df = MakeClassificationTry2(include_additional=True)

    # Step 2: Exact same train/test split as original main_pipeline.py
    group_df = df[ORIGINAL_GROUP_COLUMNS].copy()
    group_df["Agent"] = group_df["Agent"].astype(int)
    y = df["IsCanceled"]

    groups = group_df.groupby(ORIGINAL_GROUP_COLUMNS, sort=False, dropna=False).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(group_df, y, groups))

    assert len(set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])) == 0

    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)

    # Original feature view (exact columns expected by original models.py)
    orig_cols = ORIGINAL_GROUP_COLUMNS + ADDITIONAL_FEATURES
    X_orig = df[orig_cols].copy()
    X_orig["Agent"] = X_orig["Agent"].astype(int)
    X_orig_train = X_orig.iloc[train_idx].reset_index(drop=True)
    X_orig_test = X_orig.iloc[test_idx].reset_index(drop=True)

    # Try 2 feature view
    X_try2 = df.drop(columns=["IsCanceled"])
    X_try2_train = X_try2.iloc[train_idx].reset_index(drop=True)
    X_try2_test = X_try2.iloc[test_idx].reset_index(drop=True)

    print(f"\nTrain rows: {len(y_train)} | Test rows: {len(y_test)}")
    print(f"Original features: {X_orig.shape[1]} | Try 2 features: {X_try2.shape[1]}")

    # Step 3: Define Original vs Try 2 experiments
    experiments = [
        ("Original", "ORIG: LR - Selected",          build_lr(LR_FEATURES),                         X_orig_train, X_orig_test),
        ("Try 2",    "TRY2: LR (new prep)",          build_lr_try2(),                               X_try2_train, X_try2_test),
        ("Original", "ORIG: RF - Selected",          build_rf(RF_FEATURES),                         X_orig_train, X_orig_test),
        ("Try 2",    "TRY2: RF (new prep)",          build_rf_try2(),                               X_try2_train, X_try2_test),
        ("Original", "ORIG: HGB - Selected",         build_hgb(HGB_FEATURES),                       X_orig_train, X_orig_test),
        ("Original", "ORIG: HGB - Tuned (balanced)", build_final_hgb(),                             X_orig_train, X_orig_test),
        ("Try 2",    "TRY2: HGB - Default",          build_hgb_try2(tuned=False),                   X_try2_train, X_try2_test),
        ("Try 2",    "TRY2: HGB - Tuned (unweighted)", build_hgb_try2(tuned=True),                  X_try2_train, X_try2_test),
        ("Try 2",    "TRY2: HGB - Tuned (balanced)", build_hgb_try2(tuned=True, class_weight="balanced"), X_try2_train, X_try2_test),
        ("Try 2",    "TRY2: LightGBM (new prep)",    build_lgbm_try2(),                             X_try2_train, X_try2_test),
    ]

    # Step 4: Run and collect results
    rows = []
    for pipeline_name, model_name, model, X_tr, X_te in experiments:
        metrics = evaluate_cv_and_test(model, X_tr, y_train, groups_train, X_te, y_test)
        row = {"Pipeline": pipeline_name, "Model": model_name, **metrics}
        rows.append(row)
        print(
            f"{model_name:32s} | CV Acc={metrics['CV Acc']:.4f} AUC={metrics['CV AUC']:.4f} | "
            f"Test Acc={metrics['Test Acc']:.4f} F1={metrics['Test F1']:.4f} AUC={metrics['Test AUC']:.4f}"
        )

    # Step 5: Print and save comparison table
    results_df = pd.DataFrame(rows)
    out_dir = ROOT / "outputs/results/classification_try2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "simple_try2_comparison.csv"
    results_df.to_csv(out_path, index=False)

    print("\n" + "=" * 105)
    print("ORIGINAL vs TRY 2 (SIMPLE) COMPARISON")
    print("=" * 105)
    print(results_df.round(4).to_string(index=False))
    print("\nSaved to:", out_path)


if __name__ == "__main__":
    main()
