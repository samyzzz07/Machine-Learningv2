"""Phase 3: Initial Model Comparison Across 9 Diverse Algorithms.

Evaluates all 9 required models on the exact same 5-fold StratifiedGroupKFold CV
(X_train only; X_test remains untouched until final evaluation):
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. Extra Trees
  5. HistGradientBoosting
  6. XGBoost
  7. LightGBM
  8. CatBoost
  9. MLP Neural Network

Runs on Tier A (Strict Booking-Creation) and also compares top models on Tier B
(+ TotalOfSpecialRequests) and Chronological Holdout generalization.
"""

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from config import RANDOM_SEED, RESULTS_DIR
from data_loader import load_baseline_classification_df, load_cleaned_with_company
from evaluation import evaluate_cv_oof, evaluate_on_test
from features import build_feature_table
from preprocessing import build_preprocessor
from splits import get_baseline_group_split, get_chronological_split, get_cv_splits


def get_model_specs():
    return [
        (
            "MOD-01",
            "Logistic Regression",
            "target_freq_ohe",
            "standard",
            LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_SEED),
            "C=1.0, max_iter=1000",
        ),
        (
            "MOD-02",
            "Decision Tree",
            "target_freq_ohe",
            "none",
            DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=RANDOM_SEED),
            "max_depth=12, min_samples_leaf=20",
        ),
        (
            "MOD-03",
            "Random Forest",
            "target_freq_ohe",
            "none",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            "n_estimators=200, min_samples_leaf=2, max_features='sqrt'",
        ),
        (
            "MOD-04",
            "Extra Trees",
            "target_freq_ohe",
            "none",
            ExtraTreesClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            "n_estimators=200, min_samples_leaf=2, max_features='sqrt'",
        ),
        (
            "MOD-05",
            "HistGradientBoosting",
            "target_freq_ohe",
            "none",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
            "lr=0.05, max_iter=300, max_leaf_nodes=63, l2=1.0",
        ),
        (
            "MOD-06",
            "XGBoost",
            "target_freq_ohe",
            "none",
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            "n_estimators=300, lr=0.05, max_depth=6, subsample=0.8",
        ),
        (
            "MOD-07",
            "LightGBM",
            "target_freq_ohe",
            "none",
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=63,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            ),
            "n_estimators=300, lr=0.05, num_leaves=63, subsample=0.8",
        ),
        (
            "MOD-08",
            "CatBoost",
            "target_freq_ohe",
            "none",
            CatBoostClassifier(
                iterations=400,
                learning_rate=0.06,
                depth=6,
                random_seed=RANDOM_SEED,
                verbose=0,
                thread_count=-1,
                allow_writing_files=False,
            ),
            "iterations=400, lr=0.06, depth=6",
        ),
        (
            "MOD-09",
            "MLP Neural Network",
            "target_freq_ohe",
            "standard",
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                alpha=1e-3,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=40,
                early_stopping=True,
                random_state=RANDOM_SEED,
            ),
            "hidden=(128,64), alpha=1e-3, early_stopping=True",
        ),
    ]


def run_suite(cleaned_df, train_idx, test_idx, groups, tier: str, out_csv: Path):
    X_all, num_cols, high_cols, low_cols = build_feature_table(
        cleaned_df,
        tier=tier,
        include_deposit=True,
        include_arrival_days=True,
        include_engineered=True,
    )
    y = cleaned_df["IsCanceled"]

    X_train = X_all.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test = X_all.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)

    cv5 = get_cv_splits(X_train, y_train, groups_train, n_splits=5)

    rows = []
    oof_store = {}
    test_prob_store = {}

    for exp_id, name, enc, scale, clf, hp_str in get_model_specs():
        pre = build_preprocessor(
            num_cols=num_cols,
            high_card_cols=high_cols,
            low_card_cols=low_cols,
            encoding=enc,
            scaling=scale,
            min_frequency=10,
        )
        pipe = Pipeline([("preprocessor", pre), ("classifier", clf)])
        cv_res, oof_probs = evaluate_cv_oof(pipe, X_train, y_train, cv5, return_oof=True)
        test_res, test_probs, _ = evaluate_on_test(pipe, X_train, y_train, X_test, y_test)

        oof_store[name] = oof_probs
        test_prob_store[name] = test_probs

        row = {
            "Experiment ID": f"{exp_id}-{tier.upper()}",
            "Preprocessing configuration": f"{enc} | scale={scale}",
            "Selected features": f"{tier} ({X_all.shape[1]} cols)",
            "Model": name,
            "Hyperparameters": hp_str,
            "CV ROC-AUC": round(cv_res["CV ROC-AUC"], 4),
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
            f"[{row['Experiment ID']}] {name:22s} | CV-AUC={row['CV ROC-AUC']:.4f} | "
            f"Test-AUC={row['Test ROC-AUC']:.4f} | PR-AUC={row['PR-AUC']:.4f} | "
            f"Acc={row['Accuracy']:.4f} | F1={row['F1-score']:.4f} | Time={row['Training time']:.2f}s"
        )

    res_df = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False)
    res_df.to_csv(out_csv, index=False)
    return res_df, oof_store, test_prob_store, y_train, y_test


def run_chronological_check(cleaned_df, out_csv: Path):
    """Evaluate temporal generalization (train < 2017-04-01, test >= 2017-04-01)."""
    tr_idx, te_idx = get_chronological_split(cleaned_df["date"], cutoff_date="2017-04-01")
    y = cleaned_df["IsCanceled"]

    rows = []
    for inc_days in [True, False]:
        for tier in ["tier_a", "tier_b"]:
            X_all, num_cols, high_cols, low_cols = build_feature_table(
                cleaned_df,
                tier=tier,
                include_deposit=True,
                include_arrival_days=inc_days,
                include_engineered=True,
            )
            X_tr, y_tr = (
                X_all.iloc[tr_idx].reset_index(drop=True),
                y.iloc[tr_idx].reset_index(drop=True),
            )
            X_te, y_te = (
                X_all.iloc[te_idx].reset_index(drop=True),
                y.iloc[te_idx].reset_index(drop=True),
            )

            pre = build_preprocessor(
                num_cols, high_cols, low_cols, encoding="target_freq_ohe", scaling="none"
            )
            clf = LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=63,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
            pipe = Pipeline([("preprocessor", pre), ("classifier", clf)])
            res, _, _ = evaluate_on_test(pipe, X_tr, y_tr, X_te, y_te)
            rows.append(
                {
                    "Split": "Chronological (>=2017-04-01)",
                    "Tier": tier,
                    "Include arrival_days": inc_days,
                    "Train rows": len(tr_idx),
                    "Test rows": len(te_idx),
                    "Model": "LightGBM",
                    "Test ROC-AUC": round(res["ROC-AUC"], 4),
                    "PR-AUC": round(res["PR-AUC"], 4),
                    "Accuracy": round(res["Accuracy"], 4),
                    "F1-score": round(res["F1-score"], 4),
                }
            )
    df_chrono = pd.DataFrame(rows)
    df_chrono.to_csv(out_csv, index=False)
    print("\n=== Chronological Holdout Check (>= 2017-04-01) ===")
    print(df_chrono.to_string(index=False))


def main():
    out_dir = RESULTS_DIR / "model_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    clf_df = load_baseline_classification_df()
    train_idx, test_idx, groups = get_baseline_group_split(clf_df)
    cleaned_df = load_cleaned_with_company()

    print("\n=== PHASE 3A: 9-Model Comparison on Tier A (Strict Booking-Creation) ===")
    run_suite(
        cleaned_df,
        train_idx,
        test_idx,
        groups,
        tier="tier_a",
        out_csv=out_dir / "model_comparison_tier_a.csv",
    )

    print("\n=== PHASE 3B: 9-Model Comparison on Tier B (+ TotalOfSpecialRequests) ===")
    run_suite(
        cleaned_df,
        train_idx,
        test_idx,
        groups,
        tier="tier_b",
        out_csv=out_dir / "model_comparison_tier_b.csv",
    )

    run_chronological_check(cleaned_df, out_dir / "chronological_holdout_check.csv")


if __name__ == "__main__":
    main()
