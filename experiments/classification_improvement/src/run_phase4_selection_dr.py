"""Phase 4: Feature Selection & Dimensionality Reduction Experiments (Ready-to-Run).

Evaluates:
  - Mutual Information top-K selection (inside Pipeline)
  - Tree-based SelectFromModel (LightGBM importances, inside Pipeline)
  - PCA (evaluated separately on scaled features for LogisticRegression and LightGBM)
  - LDA (1-component supervised projection for binary classification)

All selectors and transformers are fitted strictly inside training folds.
"""

import sys
import warnings
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from config import RANDOM_SEED, RESULTS_DIR
from data_loader import load_baseline_classification_df, load_cleaned_with_company
from evaluation import evaluate_cv_oof
from features import build_feature_table
from preprocessing import build_preprocessor
from splits import get_baseline_group_split, get_cv_splits


def main():
    out_dir = RESULTS_DIR / "feature_selection_dr"
    out_dir.mkdir(parents=True, exist_ok=True)

    clf_df = load_baseline_classification_df()
    train_idx, _, groups = get_baseline_group_split(clf_df)
    cleaned_df = load_cleaned_with_company()

    X_all, num_cols, high_cols, low_cols = build_feature_table(
        cleaned_df,
        tier="tier_a",
        include_deposit=True,
        include_arrival_days=True,
        include_engineered=True,
    )
    y = cleaned_df["IsCanceled"]

    X_train = X_all.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    cv5 = get_cv_splits(X_train, y_train, groups_train, n_splits=5)

    def make_lgbm():
        return LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )

    pre_tree = build_preprocessor(
        num_cols, high_cols, low_cols, encoding="target_freq_ohe", scaling="none"
    )
    pre_scaled = build_preprocessor(
        num_cols, high_cols, low_cols, encoding="target_freq_ohe", scaling="standard"
    )

    experiments = [
        (
            "FS-01",
            "Full Tier A (No selection)",
            "LightGBM",
            Pipeline([("pre", pre_tree), ("clf", make_lgbm())]),
        ),
        (
            "FS-02",
            "SelectFromModel (LGBM median)",
            "LightGBM",
            Pipeline(
                [
                    ("pre", pre_tree),
                    (
                        "sel",
                        SelectFromModel(
                            LGBMClassifier(n_estimators=100, random_state=RANDOM_SEED, verbose=-1),
                            threshold="median",
                        ),
                    ),
                    ("clf", make_lgbm()),
                ]
            ),
        ),
        (
            "FS-03",
            "Mutual Information (Top 25)",
            "LightGBM",
            Pipeline(
                [
                    ("pre", pre_tree),
                    ("sel", SelectKBest(mutual_info_classif, k=25)),
                    ("clf", make_lgbm()),
                ]
            ),
        ),
        (
            "DR-01",
            "PCA (95% variance) + StandardScaler",
            "LightGBM",
            Pipeline(
                [
                    ("pre", pre_scaled),
                    ("pca", PCA(n_components=0.95, random_state=RANDOM_SEED)),
                    ("clf", make_lgbm()),
                ]
            ),
        ),
        (
            "DR-02",
            "PCA (95% variance) + StandardScaler",
            "LogisticRegression",
            Pipeline(
                [
                    ("pre", pre_scaled),
                    ("pca", PCA(n_components=0.95, random_state=RANDOM_SEED)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
                ]
            ),
        ),
        (
            "DR-03",
            "LDA (1 component, binary) + StandardScaler",
            "LogisticRegression",
            Pipeline(
                [
                    ("pre", pre_scaled),
                    ("lda", LinearDiscriminantAnalysis(n_components=1)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
                ]
            ),
        ),
    ]

    rows = []
    for exp_id, desc, model_name, pipe in experiments:
        res = evaluate_cv_oof(pipe, X_train, y_train, cv5)
        row = {
            "Experiment ID": exp_id,
            "Preprocessing configuration": desc,
            "Model": model_name,
            "CV ROC-AUC": round(res["CV ROC-AUC"], 4),
            "CV PR-AUC": round(res["CV PR-AUC"], 4),
            "CV Accuracy": round(res["CV Accuracy"], 4),
            "CV F1-score": round(res["CV F1-score"], 4),
            "Training time": round(res["Training time (s)"], 3),
        }
        rows.append(row)
        print(
            f"[{exp_id}] {desc:42s} | {model_name:18s} | CV-AUC={row['CV ROC-AUC']:.4f} | PR-AUC={row['CV PR-AUC']:.4f}"
        )

    pd.DataFrame(rows).to_csv(out_dir / "selection_dr_comparison.csv", index=False)
    print("\nSaved Phase 4 results to:", out_dir / "selection_dr_comparison.csv")


if __name__ == "__main__":
    main()
