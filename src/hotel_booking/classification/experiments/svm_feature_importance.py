import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

from sklearn.model_selection import (
    StratifiedGroupKFold,
    train_test_split
)

from ..preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from ..data_split import split_data
from ..models import build_svm


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / "outputs/results/svm_feature_importance"

N_SPLITS = 3

N_REPEATS = 2

VALIDATION_SAMPLE_SIZE = 1000

RANDOM_STATE = 42


# ==================== MAIN PIPELINE ====================

def main():

    total_start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 80)
    print("SVM - FAST PERMUTATION FEATURE IMPORTANCE")
    print("=" * 80)

    # ==================== DATA PREPARATION ====================

    df = MakeClassificationCSV(
        include_additional=True
    )

    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test

    ) = split_data(
        df,
        group_features=group_features
    )

    all_features = X_train.columns.tolist()

    print("\nNumber of features:", len(all_features))
    print("Training samples:", len(X_train))
    print("CV folds:", N_SPLITS)
    print("Permutation repeats:", N_REPEATS)
    print("Importance sample size:", VALIDATION_SAMPLE_SIZE)
    print("Class balancing: balanced")

    # ==================== CROSS-VALIDATION ====================

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(
        cv.split(
            X_train,
            y_train,
            groups_train
        )
    )

    all_results = []

    total_evaluations = (
        N_SPLITS
        * len(all_features)
        * N_REPEATS
    )

    completed_evaluations = 0

    # ==================== FOLD LOOP ====================

    for fold, (train_idx, val_idx) in enumerate(
        splits,
        start=1
    ):

        print("\n" + "=" * 80)
        print(f"FOLD {fold}/{N_SPLITS}")
        print("=" * 80)

        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]

        # Select a stratified validation subset

        if len(val_idx) > VALIDATION_SAMPLE_SIZE:

            sample_idx, _ = train_test_split(
                val_idx,
                train_size=VALIDATION_SAMPLE_SIZE,
                stratify=y_train.iloc[val_idx],
                random_state=RANDOM_STATE + fold
            )

        else:

            sample_idx = val_idx

        X_val = X_train.iloc[sample_idx].copy()
        y_val = y_train.iloc[sample_idx]

        print("Training samples:", len(X_fold_train))
        print("Full validation samples:", len(val_idx))
        print("Importance validation samples:", len(X_val))

        print(
            f"Cancellation proportion: {y_val.mean():.2%}"
        )

        # ==================== TRAIN SVM ====================

        model = build_svm(
            selected_features=all_features,
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        )

        print("\nTraining balanced SVM...", flush=True)

        train_start = time.perf_counter()

        model.fit(
            X_fold_train,
            y_fold_train
        )

        training_time = (
            time.perf_counter() - train_start
        )

        print(
            f"Training completed in {training_time:.2f} seconds",
            flush=True
        )

        # ==================== BASELINE SCORE ====================

        baseline_scores = model.decision_function(
            X_val
        )

        baseline_auc = roc_auc_score(
            y_val,
            baseline_scores
        )

        print(
            f"Sample baseline ROC-AUC: {baseline_auc:.4f}"
        )

        # ==================== PERMUTATION IMPORTANCE ====================

        rng = np.random.default_rng(
            RANDOM_STATE + fold
        )

        print("\nCalculating permutation importance...\n")

        print(
            f"{'Progress':<14}"
            f"{'Feature':<35}"
            f"{'Importance':>12}"
            f"{'Time (s)':>12}"
        )

        print("-" * 80)

        for feature in all_features:

            feature_start = time.perf_counter()

            feature_importances = []

            for repeat in range(N_REPEATS):

                X_permuted = X_val.copy()

                X_permuted[feature] = rng.permutation(
                    X_permuted[feature].to_numpy()
                )

                permuted_scores = model.decision_function(
                    X_permuted
                )

                permuted_auc = roc_auc_score(
                    y_val,
                    permuted_scores
                )

                importance = (
                    baseline_auc - permuted_auc
                )

                feature_importances.append(
                    importance
                )

                all_results.append({

                    "Fold": fold,

                    "Feature": feature,

                    "Repeat": repeat + 1,

                    "Baseline_ROC_AUC": baseline_auc,

                    "Permuted_ROC_AUC": permuted_auc,

                    "Importance": importance

                })

                completed_evaluations += 1

            feature_time = (
                time.perf_counter() - feature_start
            )

            progress = (
                f"{completed_evaluations}/{total_evaluations}"
            )

            print(
                f"{progress:<14}"
                f"{feature:<35}"
                f"{np.mean(feature_importances):>12.6f}"
                f"{feature_time:>12.2f}",
                flush=True
            )

            # Save intermediate results after every feature

            pd.DataFrame(all_results).to_csv(
                OUTPUT_DIR / "partial_importance_results.csv",
                index=False
            )

    # ==================== FINAL IMPORTANCE ====================

    results_df = pd.DataFrame(all_results)

    importance_df = (
        results_df
        .groupby("Feature")["Importance"]
        .agg(
            Importance="mean",
            Std=lambda values: values.std(ddof=0),
            Evaluations="count"
        )
        .reset_index()
        .sort_values(
            by="Importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    print("\n" + "=" * 80)
    print("FINAL SVM PERMUTATION FEATURE IMPORTANCE")
    print("=" * 80)

    print(
        importance_df.round(6).to_string(
            index=False
        )
    )

    # ==================== SAVE RESULTS ====================

    importance_df.to_csv(
        OUTPUT_DIR / "svm_permutation_importance.csv",
        index=False
    )

    results_df.to_csv(
        OUTPUT_DIR / "svm_permutation_details.csv",
        index=False
    )

    # ==================== VISUALIZATION ====================

    plt.figure(figsize=(11, 10))

    plt.barh(
        importance_df["Feature"],
        importance_df["Importance"],
        xerr=importance_df["Std"],
        capsize=3
    )

    plt.gca().invert_yaxis()

    plt.axvline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel("Decrease in ROC-AUC")

    plt.ylabel("Feature")

    plt.title(
        "Balanced SVM - Permutation Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "svm_permutation_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # ==================== EXECUTION TIME ====================

    total_time = (
        time.perf_counter() - total_start
    )

    print("\n" + "=" * 80)
    print("EXECUTION SUMMARY")
    print("=" * 80)

    print(
        f"Completed evaluations: {completed_evaluations}"
    )

    print(
        f"Total execution time: {total_time:.2f} seconds"
    )

    print(
        f"Total execution time: {total_time / 60:.2f} minutes"
    )

    print("\nResults saved to:")

    print(OUTPUT_DIR)

    return importance_df


if __name__ == "__main__":

    main()