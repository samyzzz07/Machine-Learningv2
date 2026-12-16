"""Phase 2: Controlled Preprocessing & Feature Engineering Experiments.

All comparisons are run strictly on 5-fold StratifiedGroupKFold CV on X_train
(never touching X_test!) using a fixed HistGradientBoostingClassifier probe so
we isolate the exact effect of feature tiers, encoding, scaling, and ablations.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from config import RANDOM_SEED, RESULTS_DIR
from data_loader import load_baseline_classification_df, load_cleaned_with_company
from evaluation import evaluate_cv_oof
from features import build_feature_table
from preprocessing import build_preprocessor
from splits import get_baseline_group_split, get_cv_splits


def make_probe_model():
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )


def main():
    out_dir = RESULTS_DIR / "preprocessing_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exact same train/test indices and groups as Phase 1 baseline
    clf_df = load_baseline_classification_df()
    train_idx, _, groups = get_baseline_group_split(clf_df)
    cleaned_df = load_cleaned_with_company()

    y = cleaned_df["IsCanceled"]
    y_train = y.iloc[train_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    cv5 = get_cv_splits(
        cleaned_df.iloc[train_idx].reset_index(drop=True), y_train, groups_train, n_splits=5
    )

    # Controlled experiment matrix (one hypothesis changed at a time)
    configs = [
        # 1. Feature tier comparisons (with OHE baseline encoding)
        (
            "PREP-01",
            "tier_a",
            False,
            True,
            False,
            "ohe",
            "none",
            10,
            "Tier A (no Deposit, no FE) + OHE",
        ),
        (
            "PREP-02",
            "tier_a",
            True,
            True,
            False,
            "ohe",
            "none",
            10,
            "Tier A (+Deposit, no FE) + OHE",
        ),
        (
            "PREP-03",
            "tier_a",
            True,
            True,
            True,
            "ohe",
            "none",
            10,
            "Tier A (+Deposit +FE) + OHE(min_freq=10)",
        ),
        (
            "PREP-04",
            "tier_a",
            True,
            False,
            True,
            "ohe",
            "none",
            10,
            "Tier A (+Deposit +FE, NO arrival_days) + OHE",
        ),
        # 2. Encoding comparisons on Tier A (+Deposit +FE)
        ("PREP-05", "tier_a", True, True, True, "ohe", "none", 25, "Tier A + OHE(min_freq=25)"),
        (
            "PREP-06",
            "tier_a",
            True,
            True,
            True,
            "target_ohe",
            "none",
            10,
            "Tier A + TargetEnc(high-card) + OHE(low-card)",
        ),
        (
            "PREP-07",
            "tier_a",
            True,
            True,
            True,
            "freq_ohe",
            "none",
            10,
            "Tier A + FreqEnc(high-card) + OHE(low-card)",
        ),
        (
            "PREP-08",
            "tier_a",
            True,
            True,
            True,
            "target_freq_ohe",
            "none",
            10,
            "Tier A + Target+FreqEnc(high-card) + OHE(low-card)",
        ),
        (
            "PREP-09",
            "tier_a",
            True,
            True,
            True,
            "ordinal",
            "none",
            10,
            "Tier A + OrdinalEnc(all cats)",
        ),
        # 3. Scaling check on best encoding
        (
            "PREP-10",
            "tier_a",
            True,
            True,
            True,
            "target_freq_ohe",
            "robust",
            10,
            "Tier A + Target+FreqEnc + RobustScaler",
        ),
        # 4. Tier B (+ TotalOfSpecialRequests) sensitivity comparison
        (
            "PREP-11",
            "tier_b",
            True,
            True,
            True,
            "target_freq_ohe",
            "none",
            10,
            "Tier B (+SpecialRequests) + Target+FreqEnc + OHE",
        ),
    ]

    rows = []
    for exp_id, tier, inc_dep, inc_days, inc_fe, enc, scale, min_freq, desc in configs:
        X_all, num_cols, high_cols, low_cols = build_feature_table(
            cleaned_df,
            tier=tier,
            include_deposit=inc_dep,
            include_arrival_days=inc_days,
            include_engineered=inc_fe,
        )
        X_train = X_all.iloc[train_idx].reset_index(drop=True)

        pre = build_preprocessor(
            num_cols=num_cols,
            high_card_cols=high_cols,
            low_card_cols=low_cols,
            encoding=enc,
            scaling=scale,
            min_frequency=min_freq,
        )
        pipe = Pipeline([("preprocessor", pre), ("classifier", make_probe_model())])
        cv_res = evaluate_cv_oof(pipe, X_train, y_train, cv5)

        row = {
            "Experiment ID": exp_id,
            "Preprocessing configuration": desc,
            "Selected features": f"{tier} ({X_all.shape[1]} raw cols)",
            "Model": "HistGradientBoosting (probe)",
            "Hyperparameters": "lr=0.05, max_iter=200, max_leaf_nodes=31",
            "CV ROC-AUC": round(cv_res["CV ROC-AUC"], 4),
            "CV ROC-AUC std": round(cv_res["CV ROC-AUC std"], 4),
            "CV PR-AUC": round(cv_res["CV PR-AUC"], 4),
            "CV Accuracy": round(cv_res["CV Accuracy"], 4),
            "CV Precision": round(cv_res["CV Precision"], 4),
            "CV Recall": round(cv_res["CV Recall"], 4),
            "CV F1-score": round(cv_res["CV F1-score"], 4),
            "Training time": round(cv_res["Training time (s)"], 3),
            "Inference time": round(cv_res["Inference time (s)"], 3),
        }
        rows.append(row)
        print(
            f"[{exp_id}] {desc:52s} | CV-AUC={row['CV ROC-AUC']:.4f} (+/-{row['CV ROC-AUC std']:.4f}) | "
            f"PR-AUC={row['CV PR-AUC']:.4f} | F1={row['CV F1-score']:.4f} | Time={row['Training time']:.2f}s"
        )

    res_df = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False)
    res_df.to_csv(out_dir / "preprocessing_comparison.csv", index=False)
    print("\nSaved Phase 2 results to:", out_dir / "preprocessing_comparison.csv")


if __name__ == "__main__":
    main()
