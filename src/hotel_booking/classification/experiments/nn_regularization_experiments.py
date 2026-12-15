import time

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import torch

from ..nn_model import build_nn

from .nn_experiments import evaluate_nn

from ..overfitting_analysis import (
    prepare_data,
    validate_features
)


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / (
    "outputs/results/nn_regularization"
)

BASELINE_PATH = ROOT / (
    "outputs/results/nn_baseline/"
    "nn_baseline_comparison.csv"
)

DROPOUT_VALUES = [
    0.1,
    0.2,
    0.3,
    0.4
]

HIDDEN_LAYERS = (128, 64, 32)

EPOCHS = 50

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.0001

BATCH_SIZE = 512

MAX_GAP = 0.015

DEVICE = "cuda"


# ==================== LOAD BASELINE ====================

def load_baseline():

    if not BASELINE_PATH.exists():

        raise FileNotFoundError(
            f"Baseline results not found: {BASELINE_PATH}"
        )

    baseline_df = pd.read_csv(
        BASELINE_PATH
    )

    baseline = baseline_df.loc[

        baseline_df["Model"]
        == "NN - Full Features - Balanced"
    ]

    if len(baseline) != 1:

        raise ValueError(
            "Expected exactly one balanced NN baseline."
        )

    summary = baseline.iloc[0].to_dict()

    summary["Model"] = "Experiment 1 - Baseline"

    summary["dropout"] = 0.0

    summary["hidden_layers"] = str(
        HIDDEN_LAYERS
    )

    summary["epochs"] = EPOCHS

    summary["weight_decay"] = WEIGHT_DECAY

    summary["learning_rate"] = LEARNING_RATE

    summary["batch_size"] = BATCH_SIZE

    return summary


# ==================== SAVE RESULTS ====================

def save_results(comparison):

    comparison_df = pd.DataFrame(
        comparison
    )

    baseline_auc = comparison_df.iloc[0][
        "val_roc_auc"
    ]

    baseline_gap = comparison_df.iloc[0][
        "overfitting_gap"
    ]

    comparison_df["auc_change_pp"] = (

        comparison_df["val_roc_auc"]

        - baseline_auc

    ) * 100

    comparison_df["gap_reduction_pp"] = (

        baseline_gap

        - comparison_df["overfitting_gap"]

    ) * 100

    comparison_df["accepted"] = (

        comparison_df["overfitting_gap"]

        <= MAX_GAP
    )

    comparison_df.to_csv(

        OUTPUT_DIR / "nn_dropout_comparison.csv",

        index=False
    )

    return comparison_df


# ==================== VISUALIZATIONS ====================

def save_visualizations(df):

    # Training vs validation ROC-AUC

    plt.figure(figsize=(10, 6))

    plt.plot(

        df["dropout"],

        df["train_roc_auc"] * 100,

        marker="o",

        label="Training ROC-AUC"
    )

    plt.plot(

        df["dropout"],

        df["val_roc_auc"] * 100,

        marker="o",

        label="Validation ROC-AUC"
    )

    plt.xlabel("Dropout Rate")

    plt.ylabel("ROC-AUC (%)")

    plt.title(
        "Neural Network - Effect of Dropout on ROC-AUC"
    )

    plt.xticks(df["dropout"])

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "dropout_roc_auc.png",

        dpi=300
    )

    plt.close()

    # ==================== GENERALIZATION GAP ====================

    plt.figure(figsize=(10, 6))

    bars = plt.bar(

        df["dropout"].astype(str),

        df["overfitting_gap"] * 100
    )

    plt.bar_label(

        bars,

        fmt="%.2f",

        padding=3
    )

    plt.axhline(

        MAX_GAP * 100,

        color="red",

        linestyle="--",

        label="Maximum accepted gap: 1.5 pp"
    )

    plt.xlabel("Dropout Rate")

    plt.ylabel("Generalization Gap (pp)")

    plt.title(
        "Neural Network - Effect of Dropout on Overfitting"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "dropout_generalization_gap.png",

        dpi=300
    )

    plt.close()

    # ==================== VALIDATION METRICS ====================

    plt.figure(figsize=(10, 6))

    metrics = [

        ("val_accuracy", "Accuracy"),

        ("val_precision", "Precision"),

        ("val_recall", "Recall"),

        ("val_f1", "F1"),

        ("val_roc_auc", "ROC-AUC"),

        ("val_pr_auc", "PR-AUC")
    ]

    for metric, label in metrics:

        plt.plot(

            df["dropout"],

            df[metric] * 100,

            marker="o",

            label=label
        )

    plt.xlabel("Dropout Rate")

    plt.ylabel("Validation Score (%)")

    plt.title(
        "Neural Network - Validation Metrics vs Dropout"
    )

    plt.xticks(df["dropout"])

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "dropout_validation_metrics.png",

        dpi=300
    )

    plt.close()


# ==================== FINAL COMPARISON ====================

def display_comparison(df):

    print("\n" + "=" * 150)

    print(
        "NEURAL NETWORK DROPOUT EXPERIMENTS - FINAL COMPARISON"
    )

    print("=" * 150)

    display_df = df[[

        "Model",

        "dropout",

        "val_accuracy",

        "val_precision",

        "val_recall",

        "val_f1",

        "train_roc_auc",

        "val_roc_auc",

        "val_pr_auc",

        "overfitting_gap",

        "auc_change_pp",

        "gap_reduction_pp",

        "training_time"

    ]].copy()

    display_df["overfitting_gap"] *= 100

    display_df = display_df.rename(

        columns={

            "dropout": "Dropout",

            "val_accuracy": "Accuracy",

            "val_precision": "Precision",

            "val_recall": "Recall",

            "val_f1": "F1",

            "train_roc_auc": "Train AUC",

            "val_roc_auc": "Val AUC",

            "val_pr_auc": "PR-AUC",

            "overfitting_gap": "Gap (pp)",

            "auc_change_pp": "AUC Change (pp)",

            "gap_reduction_pp": "Gap Reduction (pp)",

            "training_time": "Fit Time (s)"
        }
    )

    print(

        display_df.round(4).to_string(

            index=False
        )
    )

    # ==================== BEST VALIDATION AUC ====================

    best_auc = df.loc[
        df["val_roc_auc"].idxmax()
    ]

    print("\nBEST VALIDATION ROC-AUC")

    print("-" * 60)

    print(
        "Experiment:", best_auc["Model"]
    )

    print(
        "Dropout:", best_auc["dropout"]
    )

    print(

        f"Validation ROC-AUC: "
        f"{best_auc['val_roc_auc']:.4%}"
    )

    print(

        f"Generalization gap: "
        f"{best_auc['overfitting_gap'] * 100:.4f} pp"
    )

    # ==================== SMALLEST GAP ====================

    best_gap = df.loc[
        df["overfitting_gap"].idxmin()
    ]

    print("\nSMALLEST GENERALIZATION GAP")

    print("-" * 60)

    print(
        "Experiment:", best_gap["Model"]
    )

    print(
        "Dropout:", best_gap["dropout"]
    )

    print(

        f"Validation ROC-AUC: "
        f"{best_gap['val_roc_auc']:.4%}"
    )

    print(

        f"Generalization gap: "
        f"{best_gap['overfitting_gap'] * 100:.4f} pp"
    )

    # ==================== ACCEPTED CONFIGURATIONS ====================

    accepted = df.loc[
        df["accepted"]
    ]

    print("\nCONFIGURATIONS SATISFYING THE GAP CONSTRAINT")

    print("-" * 60)

    if accepted.empty:

        print(
            "No configuration satisfies the 1.5 pp constraint yet."
        )

    else:

        best_accepted = accepted.sort_values(

            ["val_roc_auc", "overfitting_gap"],

            ascending=[False, True]

        ).iloc[0]

        print(
            "Experiment:", best_accepted["Model"]
        )

        print(
            "Dropout:", best_accepted["dropout"]
        )

        print(

            f"Validation ROC-AUC: "
            f"{best_accepted['val_roc_auc']:.4%}"
        )

        print(

            f"Generalization gap: "
            f"{best_accepted['overfitting_gap'] * 100:.4f} pp"
        )


# ==================== MAIN PIPELINE ====================

def main():

    execution_start = time.perf_counter()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    print("=" * 90)

    print(
        "NEURAL NETWORK - DROPOUT EXPERIMENTS"
    )

    print("=" * 90)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    print(

        "GPU:",

        torch.cuda.get_device_name(0)
    )

    # ==================== DATA PREPARATION ====================

    (

        df,

        group_features,

        X_train,

        y_train,

        splits

    ) = prepare_data()

    all_features = X_train.columns.tolist()

    if len(all_features) != 25:

        raise ValueError(
            "Expected exactly 25 features."
        )

    # ==================== EXISTING BASELINE ====================

    baseline = load_baseline()

    comparison = [baseline]

    all_fold_results = []

    print("\nLoaded existing balanced NN baseline.")

    print(

        f"Baseline validation ROC-AUC: "
        f"{baseline['val_roc_auc']:.4%}"
    )

    print(

        f"Baseline generalization gap: "
        f"{baseline['overfitting_gap'] * 100:.4f} pp"
    )

    # ==================== DROPOUT EXPERIMENTS ====================

    for experiment_number, dropout in enumerate(

        DROPOUT_VALUES,

        start=2
    ):

        name = (

            f"Experiment {experiment_number} - "

            f"Dropout {dropout}"
        )

        print("\n" + "=" * 90)

        print(name)

        print("=" * 90)

        print("Hidden layers:", HIDDEN_LAYERS)

        print("Dropout:", dropout)

        print("Epochs:", EPOCHS)

        print("Weight decay:", WEIGHT_DECAY)

        model = build_nn(

            selected_features=all_features,

            class_weight="balanced",

            hidden_layers=HIDDEN_LAYERS,

            learning_rate=LEARNING_RATE,

            weight_decay=WEIGHT_DECAY,

            batch_size=BATCH_SIZE,

            epochs=EPOCHS,

            dropout=dropout,

            device=DEVICE,

            verbose=True
        )

        validate_features(

            model,

            all_features
        )

        summary, fold_rows = evaluate_nn(

            name,

            model,

            X_train,

            y_train,

            splits
        )

        summary["features"] = len(
            all_features
        )

        summary["dropout"] = dropout

        summary["hidden_layers"] = str(
            HIDDEN_LAYERS
        )

        summary["epochs"] = EPOCHS

        summary["weight_decay"] = WEIGHT_DECAY

        summary["learning_rate"] = LEARNING_RATE

        summary["batch_size"] = BATCH_SIZE

        comparison.append(summary)

        all_fold_results.extend(
            fold_rows
        )

        # Save progress after every experiment.

        save_results(comparison)

        pd.DataFrame(all_fold_results).to_csv(

            OUTPUT_DIR / "nn_dropout_fold_results.csv",

            index=False
        )

    # ==================== FINAL RESULTS ====================

    comparison_df = save_results(
        comparison
    )

    display_comparison(
        comparison_df
    )

    save_visualizations(
        comparison_df
    )

    execution_time = (

        time.perf_counter()

        - execution_start
    )

    print("\n" + "=" * 90)

    print("EXECUTION SUMMARY")

    print("=" * 90)

    print(

        f"Total execution time: "
        f"{execution_time:.2f} seconds"
    )

    print(

        f"Total execution time: "
        f"{execution_time / 60:.2f} minutes"
    )

    print("\nResults saved to:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()