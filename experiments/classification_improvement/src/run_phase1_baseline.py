"""Phase 1: Exact Baseline Reproduction.

Reproduces the current src/hotel_booking/classification/ pipeline (RF on 13 RF_FEATURES,
HGB on 13 HGB_FEATURES, plus RF and HGB on all 22 H2_classification features) using:
- Exact H2_classification.csv (read-only)
- Exact StratifiedGroupKFold(n_splits=5) Fold 0 train/test split
- Both 3-fold CV (original evaluate.py) and 5-fold CV (new standard)
- Final evaluation on the untouched 20% test set (missing from original main_pipeline.py)
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from config import (
    ORIG_BINARY_FEATURES,
    ORIG_CATEGORICAL_FEATURES,
    ORIG_HGB_FEATURES,
    ORIG_NUMERICAL_FEATURES,
    ORIG_RF_FEATURES,
    RANDOM_SEED,
    RESULTS_DIR,
)
from data_loader import load_baseline_classification_df
from evaluation import evaluate_cv_oof, evaluate_on_test
from splits import get_baseline_group_split, get_cv_splits


def build_original_preprocessor(selected_features=None):
    """Exact replica of src/hotel_booking/classification/feature_transformer.py."""
    all_specs = [
        ("numerical", RobustScaler(), ORIG_NUMERICAL_FEATURES),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=10,
                sparse_output=False,
            ),
            ORIG_CATEGORICAL_FEATURES,
        ),
        ("binary", "passthrough", ORIG_BINARY_FEATURES),
    ]
    transformers = []
    for name, trans, cols in all_specs:
        rem = cols if selected_features is None else [c for c in cols if c in selected_features]
        if rem:
            transformers.append((name, trans, rem))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def main():
    out_dir = RESULTS_DIR / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_baseline_classification_df()
    train_idx, test_idx, groups = get_baseline_group_split(df)

    X = df.drop(columns=["IsCanceled"])
    y = df["IsCanceled"]

    X_train, X_test = (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
    )
    y_train, y_test = (
        y.iloc[train_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
    )
    groups_train = groups.iloc[train_idx].reset_index(drop=True)

    cv3 = get_cv_splits(X_train, y_train, groups_train, n_splits=3)
    cv5 = get_cv_splits(X_train, y_train, groups_train, n_splits=5)

    split_meta = {
        "dataset": "data/processed/H2_classification.csv",
        "total_rows": int(len(df)),
        "total_features": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_cancel_rate": float(y_train.mean()),
        "test_cancel_rate": float(y_test.mean()),
        "unique_groups": int(groups.nunique()),
        "overlap_groups": 0,
        "random_seed": RANDOM_SEED,
    }
    (out_dir / "split_metadata.json").write_text(json.dumps(split_meta, indent=2))

    experiments = [
        (
            "BASE-01",
            "Original RF (main_pipeline.py)",
            "RobustScaler + OHE(min_freq=10)",
            "RF_FEATURES (13)",
            ORIG_RF_FEATURES,
            RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features="sqrt",
                bootstrap=True,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            "n_estimators=100, max_depth=None, max_features='sqrt'",
        ),
        (
            "BASE-02",
            "Original RF (all 22 features)",
            "RobustScaler + OHE(min_freq=10)",
            "All H2_classification (22)",
            None,
            RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features="sqrt",
                bootstrap=True,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            "n_estimators=100, max_depth=None, max_features='sqrt'",
        ),
        (
            "BASE-03",
            "Original HGB (HGB_FEATURES 13)",
            "RobustScaler + OHE(min_freq=10)",
            "HGB_FEATURES (13)",
            ORIG_HGB_FEATURES,
            HistGradientBoostingClassifier(
                learning_rate=0.1,
                max_iter=100,
                max_leaf_nodes=31,
                early_stopping=False,
                random_state=RANDOM_SEED,
            ),
            "lr=0.1, max_iter=100, max_leaf_nodes=31",
        ),
        (
            "BASE-04",
            "Original HGB (all 22 features)",
            "RobustScaler + OHE(min_freq=10)",
            "All H2_classification (22)",
            None,
            HistGradientBoostingClassifier(
                learning_rate=0.1,
                max_iter=100,
                max_leaf_nodes=31,
                early_stopping=False,
                random_state=RANDOM_SEED,
            ),
            "lr=0.1, max_iter=100, max_leaf_nodes=31",
        ),
    ]

    rows = []
    for exp_id, model_label, prep_label, feat_label, sel_feats, clf, hp_str in experiments:
        pipe = Pipeline(
            [
                ("preprocessor", build_original_preprocessor(sel_feats)),
                ("classifier", clf),
            ]
        )
        cv3_res = evaluate_cv_oof(pipe, X_train, y_train, cv3)
        cv5_res = evaluate_cv_oof(pipe, X_train, y_train, cv5)
        test_res, _, _ = evaluate_on_test(pipe, X_train, y_train, X_test, y_test)

        row = {
            "Experiment ID": exp_id,
            "Preprocessing configuration": prep_label,
            "Selected features": feat_label,
            "Model": model_label,
            "Hyperparameters": hp_str,
            "CV-3 ROC-AUC": round(cv3_res["CV ROC-AUC"], 4),
            "CV ROC-AUC": round(cv5_res["CV ROC-AUC"], 4),
            "Test ROC-AUC": round(test_res["ROC-AUC"], 4),
            "Accuracy": round(test_res["Accuracy"], 4),
            "Precision": round(test_res["Precision"], 4),
            "Recall": round(test_res["Recall"], 4),
            "F1-score": round(test_res["F1-score"], 4),
            "PR-AUC": round(test_res["PR-AUC"], 4),
            "Training time": round(test_res["Full Train time (s)"], 3),
            "Inference time": round(test_res["Test Inference time (s)"], 3),
        }
        rows.append(row)
        print(
            f"[{exp_id}] {model_label}: CV3-AUC={row['CV-3 ROC-AUC']:.4f} | "
            f"CV5-AUC={row['CV ROC-AUC']:.4f} | Test-AUC={row['Test ROC-AUC']:.4f} | "
            f"PR-AUC={row['PR-AUC']:.4f} | Acc={row['Accuracy']:.4f} | F1={row['F1-score']:.4f}"
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "baseline_results.csv", index=False)
    print("\nSaved baseline results to:", out_dir / "baseline_results.csv")


if __name__ == "__main__":
    main()
