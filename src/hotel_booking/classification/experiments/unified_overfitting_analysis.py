import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import overfitting_analysis as shared

from ..models import (
    HGB_FEATURES,
    RF_FEATURES,
    LR_FEATURES,
    SVM_FEATURES,
    NN_FEATURES,
    build_hgb,
    build_rf,
    build_svm
)

from ..hgb_tuned import build_final_hgb
from ..rf_tuned import build_final_rf

from ..lr_tuned import (
    LR_BASELINE_PARAMS,
    build_tuned_lr,
    build_final_lr
)

from ..svm_tuned import build_final_svm

from ..nn_tuned import (
    NN_BASELINE_PARAMS,
    build_tuned_nn
)

from ..nn_final import build_final_nn


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / (
    "outputs/results/unified_overfitting_analysis"
)

MAX_GAP = 0.015


# ==================== MODEL CONFIGURATIONS ====================

def build_experiments():

    return [

        (
            "HGB Baseline",
            build_hgb(
                HGB_FEATURES,
                class_weight="balanced"
            ),
            HGB_FEATURES
        ),

        (
            "HGB Tuned",
            build_final_hgb(),
            HGB_FEATURES
        ),

        (
            "RF Baseline",
            build_rf(
                RF_FEATURES,
                class_weight="balanced"
            ),
            RF_FEATURES
        ),

        (
            "RF Tuned",
            build_final_rf(),
            RF_FEATURES
        ),

        (
            "LR Baseline",
            build_tuned_lr(
                selected_features=LR_FEATURES,
                params=LR_BASELINE_PARAMS.copy()
            ),
            LR_FEATURES
        ),

        (
            "LR Tuned",
            build_final_lr(),
            LR_FEATURES
        ),

        (
            "SVM Baseline",
            build_svm(
                selected_features=SVM_FEATURES,
                C=1.0,
                gamma="scale",
                class_weight="balanced"
            ),
            SVM_FEATURES
        ),

        (
            "SVM Tuned",
            build_final_svm(),
            SVM_FEATURES
        ),

        (
            "NN Baseline",
            build_tuned_nn(
                selected_features=NN_FEATURES,
                params=NN_BASELINE_PARAMS.copy(),
                device="cuda",
                verbose=False
            ),
            NN_FEATURES
        ),

        (
            "NN Tuned",
            build_final_nn(
                device="cuda",
                verbose=False
            ),
            NN_FEATURES
        )
    ]


# ==================== GRAPH HELPER ====================

def save_graph(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==================== TRAIN VS VALIDATION GRAPHS ====================

def plot_train_vs_validation(df, metric):

    positions = np.arange(len(df))

    width = 0.36

    plt.figure(figsize=(16, 7))

    train_bars = plt.bar(
        positions - width / 2,
        df[f"train_{metric}"] * 100,
        width,
        label="Training"
    )

    val_bars = plt.bar(
        positions + width / 2,
        df[f"val_{metric}"] * 100,
        width,
        label="Validation"
    )

    plt.bar_label(
        train_bars,
        fmt="%.2f",
        padding=3,
        fontsize=8
    )

    plt.bar_label(
        val_bars,
        fmt="%.2f",
        padding=3,
        fontsize=8
    )

    plt.xticks(
        positions,
        df["Model"],
        rotation=20,
        ha="right"
    )

    plt.ylabel(f"{metric.upper()} (%)")

    plt.title(
        f"All Classifiers - Training vs Validation "
        f"{metric.upper()}"
    )

    plt.ylim(0, 108)

    plt.legend()

    plt.grid(axis="y", alpha=0.2)

    save_graph(
        f"train_vs_validation_{metric}.png"
    )


# ==================== GENERALIZATION GAP ====================

def plot_generalization_gap(df):

    plt.figure(figsize=(14, 7))

    colors = [
        "seagreen"
        if gap <= MAX_GAP
        else "firebrick"
        for gap in df["overfitting_gap"]
    ]

    bars = plt.bar(
        df["Model"],
        df["overfitting_gap"] * 100,
        color=colors
    )

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=4
    )

    plt.axhline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum accepted gap: 1.5 pp"
    )

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.ylabel("Absolute ROC-AUC Gap (pp)")

    plt.title(
        "Unified Overfitting Analysis - All Classifiers"
    )

    plt.legend()

    plt.grid(axis="y", alpha=0.2)

    save_graph(
        "roc_auc_generalization_gap.png"
    )


# ==================== AUC VS GAP ====================

def plot_auc_vs_gap(df):

    plt.figure(figsize=(12, 8))

    for _, row in df.iterrows():

        marker = (
            "o"
            if row["Model"].endswith("Baseline")
            else "D"
        )

        plt.scatter(
            row["overfitting_gap"] * 100,
            row["val_roc_auc"] * 100,
            s=110,
            marker=marker,
            label=row["Model"]
        )

    plt.axvline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum accepted gap"
    )

    plt.xlabel("Generalization Gap (pp)")

    plt.ylabel("Validation ROC-AUC (%)")

    plt.title(
        "All Classifiers - Performance vs Generalization"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    save_graph("auc_vs_gap.png")


# ==================== TRAINING TIME ====================

def plot_training_time(df):

    plt.figure(figsize=(14, 7))

    bars = plt.bar(
        df["Model"],
        df["training_time"]
    )

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=4
    )

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.ylabel("Average Fit Time per Fold (s)")

    plt.title(
        "All Classifiers - Training Time Comparison"
    )

    plt.grid(axis="y", alpha=0.2)

    save_graph("training_time.png")


# ==================== FINAL CLASSIFIER COMPARISON ====================

def plot_final_classifiers(df):

    tuned = df.loc[
        df["Model"].str.endswith("Tuned")
    ].sort_values(
        "val_roc_auc",
        ascending=False
    )

    positions = np.arange(len(tuned))

    width = 0.35

    plt.figure(figsize=(12, 7))

    auc_bars = plt.bar(
        positions - width / 2,
        tuned["val_roc_auc"] * 100,
        width,
        label="ROC-AUC"
    )

    f1_bars = plt.bar(
        positions + width / 2,
        tuned["val_f1"] * 100,
        width,
        label="F1-score"
    )

    plt.bar_label(
        auc_bars,
        fmt="%.2f",
        padding=4
    )

    plt.bar_label(
        f1_bars,
        fmt="%.2f",
        padding=4
    )

    plt.xticks(
        positions,
        tuned["Model"]
    )

    plt.ylabel("Validation Score (%)")

    plt.title(
        "Final Tuned Classifiers - Performance Comparison"
    )

    plt.ylim(0, 105)

    plt.legend()

    plt.grid(axis="y", alpha=0.2)

    save_graph(
        "final_classifiers_comparison.png"
    )


# ==================== SAVE RESULTS ====================

def save_results(comparison, all_fold_results):

    comparison_df = pd.DataFrame(comparison)

    comparison_df["accepted"] = (
        comparison_df["overfitting_gap"] <= MAX_GAP
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "overfitting_comparison.csv",
        index=False
    )

    pd.DataFrame(all_fold_results).to_csv(
        OUTPUT_DIR / "fold_results.csv",
        index=False
    )

    return comparison_df


# ==================== DISPLAY COMPARISON ====================

def display_comparison(df):

    columns = [
        "Model",
        "Features",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "train_roc_auc",
        "val_roc_auc",
        "val_pr_auc",
        "overfitting_gap",
        "training_time",
        "accepted"
    ]

    display_df = df[columns].copy()

    display_df["overfitting_gap"] *= 100

    display_df = display_df.rename(
        columns={
            "val_accuracy": "Accuracy",
            "val_precision": "Precision",
            "val_recall": "Recall",
            "val_f1": "F1",
            "train_roc_auc": "Train AUC",
            "val_roc_auc": "Val AUC",
            "val_pr_auc": "PR-AUC",
            "overfitting_gap": "Gap (pp)",
            "training_time": "Fit Time (s)",
            "accepted": "Accepted"
        }
    )

    print("\n" + "=" * 160)

    print("UNIFIED OVERFITTING ANALYSIS - FINAL COMPARISON")

    print("=" * 160)

    print(
        display_df.round(4).to_string(
            index=False
        )
    )


# ==================== MAIN PIPELINE ====================

def main():

    start_time = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 100)

    print(
        "HGB, RF, LR, SVM AND NN "
        "- UNIFIED OVERFITTING ANALYSIS"
    )

    print("=" * 100)

    # ==================== PREPARE DATA ====================

    (
        df,
        group_features,
        X_train,
        y_train,
        splits
    ) = shared.prepare_data()

    experiments = build_experiments()

    comparison = []

    all_fold_results = []

    # ==================== EVALUATE MODELS ====================

    for index, (name, model, features) in enumerate(
        experiments,
        start=1
    ):

        print("\n" + "=" * 100)

        print(
            f"Evaluating model "
            f"{index}/{len(experiments)}: {name}"
        )

        print("=" * 100)

        shared.validate_features(
            model,
            features
        )

        metrics, fold_results = shared.evaluate_model(
            model,
            X_train,
            y_train,
            splits
        )

        # Use the same absolute gap definition
        # for every classifier.

        metrics["overfitting_gap"] = abs(
            metrics["train_roc_auc"]
            - metrics["val_roc_auc"]
        )

        shared.display_model_results(
            name,
            metrics
        )

        comparison.append({
            "Model": name,
            "Features": len(features),
            **metrics
        })

        for row in fold_results:

            all_fold_results.append({
                "Model": name,
                **row
            })

        # Save progress after each model.

        save_results(
            comparison,
            all_fold_results
        )

    # ==================== FINAL RESULTS ====================

    comparison_df = save_results(
        comparison,
        all_fold_results
    )

    display_comparison(comparison_df)

    # ==================== FINAL TUNED CLASSIFIERS ====================

    tuned_df = comparison_df.loc[
        comparison_df["Model"].str.endswith("Tuned")
    ].sort_values(
        ["val_roc_auc", "overfitting_gap"],
        ascending=[False, True]
    )

    tuned_df.to_csv(
        OUTPUT_DIR / "final_classifiers_comparison.csv",
        index=False
    )

    print("\n" + "=" * 100)

    print("FINAL TUNED CLASSIFIERS")

    print("=" * 100)

    display_comparison(tuned_df)

    accepted = tuned_df.loc[
        tuned_df["accepted"]
    ]

    if not accepted.empty:

        best = accepted.iloc[0]

        print("\nBEST ACCEPTED CLASSIFIER")

        print("Model:", best["Model"])

        print(
            f"Validation ROC-AUC: "
            f"{best['val_roc_auc']:.4%}"
        )

        print(
            f"Generalization gap: "
            f"{best['overfitting_gap'] * 100:.4f} pp"
        )

    else:

        print(
            "\nNo tuned classifier satisfies "
            "the 1.5 pp constraint."
        )

    # ==================== GENERATE GRAPHS ====================

    for metric in shared.SCORING:

        plot_train_vs_validation(
            comparison_df,
            metric
        )

    plot_generalization_gap(comparison_df)

    plot_auc_vs_gap(comparison_df)

    plot_training_time(comparison_df)

    plot_final_classifiers(comparison_df)

    # ==================== EXECUTION SUMMARY ====================

    duration = time.perf_counter() - start_time

    print("\n" + "=" * 100)

    print("EXECUTION SUMMARY")

    print("=" * 100)

    print(
        "Total evaluated configurations:",
        len(comparison_df)
    )

    print(
        "Accepted tuned classifiers:",
        len(accepted),
        "/",
        len(tuned_df)
    )

    print(
        f"Total execution time: "
        f"{duration:.2f} seconds"
    )

    print(
        f"Total execution time: "
        f"{duration / 60:.2f} minutes"
    )

    print("\nResults saved to:")

    print(OUTPUT_DIR)

    return comparison_df


if __name__ == "__main__":

    main()