import time
from pathlib import Path

import numpy as np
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

OUTPUT_DIR = ROOT / "outputs/results/nn_epochs"

WEIGHT_DECAY_RESULTS_PATH = ROOT / (
    "outputs/results/nn_weight_decay/"
    "nn_weight_decay_comparison.csv"
)

WEIGHT_DECAY_FOLDS_PATH = ROOT / (
    "outputs/results/nn_weight_decay/"
    "nn_weight_decay_fold_results.csv"
)

COMPARISON_PATH = (
    OUTPUT_DIR / "nn_epoch_comparison.csv"
)

FOLD_RESULTS_PATH = (
    OUTPUT_DIR / "nn_epoch_fold_results.csv"
)

EXPERIMENTS = [
    (12, 40),
    (13, 30),
    (14, 20),
    (15, 15),
    (16, 10)
]

BASELINE_EPOCHS = 50

HIDDEN_LAYERS = (128, 64, 32)

DROPOUT = 0.6

WEIGHT_DECAY = 0.01

LEARNING_RATE = 0.001

BATCH_SIZE = 512

MAX_GAP = 0.015

DEVICE = "cuda"


# ==================== LOAD BASELINE ====================

def load_baseline():

    if not WEIGHT_DECAY_RESULTS_PATH.exists():

        raise FileNotFoundError(
            "Previous weight decay results were not found."
        )

    previous_results = pd.read_csv(
        WEIGHT_DECAY_RESULTS_PATH
    )

    baseline = previous_results.loc[

        np.isclose(
            previous_results["weight_decay"],
            WEIGHT_DECAY
        )

        &

        np.isclose(
            previous_results["dropout"],
            DROPOUT
        )

        &

        (
            previous_results["epochs"]
            == BASELINE_EPOCHS
        )
    ]

    if len(baseline) != 1:

        raise ValueError(
            "Expected exactly one baseline configuration."
        )

    summary = baseline.iloc[0].to_dict()

    summary["Model"] = "Experiment 9 - Baseline"

    return summary


# ==================== LOAD BASELINE FOLDS ====================

def load_baseline_folds():

    if not WEIGHT_DECAY_FOLDS_PATH.exists():

        raise FileNotFoundError(
            "Previous weight decay fold results were not found."
        )

    folds = pd.read_csv(
        WEIGHT_DECAY_FOLDS_PATH
    )

    folds = folds.loc[
        folds["Model"]
        == "Experiment 9 - Weight Decay 0.01"
    ].copy()

    if folds.empty:

        raise ValueError(
            "Experiment 9 fold results were not found."
        )

    folds["Model"] = "Experiment 9 - Baseline"

    return folds.to_dict(
        orient="records"
    )


# ==================== SAVE RESULTS ====================

def save_results(comparison):

    df = pd.DataFrame(comparison)

    df = df.sort_values(
        "epochs",
        ascending=False
    ).reset_index(drop=True)

    baseline = df.loc[
        df["epochs"] == BASELINE_EPOCHS
    ].iloc[0]

    df["auc_change_pp"] = (

        df["val_roc_auc"]
        - baseline["val_roc_auc"]

    ) * 100

    df["f1_change_pp"] = (

        df["val_f1"]
        - baseline["val_f1"]

    ) * 100

    df["gap_reduction_pp"] = (

        baseline["overfitting_gap"]
        - df["overfitting_gap"]

    ) * 100

    df["time_reduction_pct"] = (

        1 - (
            df["training_time"]
            / baseline["training_time"]
        )

    ) * 100

    df["accepted"] = (
        df["overfitting_gap"] <= MAX_GAP
    )

    df.to_csv(
        COMPARISON_PATH,
        index=False
    )

    return df


# ==================== SAVE GRAPH HELPER ====================

def save_graph(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==================== VISUALIZATIONS ====================

def save_visualizations(df):

    df = df.sort_values("epochs")

    # ==================== GRAPH 1 ====================
    # Training and validation ROC-AUC

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["epochs"],
        df["train_roc_auc"] * 100,
        marker="o",
        label="Training ROC-AUC"
    )

    plt.plot(
        df["epochs"],
        df["val_roc_auc"] * 100,
        marker="o",
        label="Validation ROC-AUC"
    )

    plt.xlabel("Number of Epochs")

    plt.ylabel("ROC-AUC (%)")

    plt.title(
        "Neural Network - Effect of Epochs on ROC-AUC"
    )

    plt.xticks(df["epochs"])

    plt.legend()

    plt.grid(alpha=0.3)

    save_graph("epochs_roc_auc.png")

    # ==================== GRAPH 2 ====================
    # Generalization gap

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        df["epochs"].astype(str),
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

    plt.xlabel("Number of Epochs")

    plt.ylabel("Generalization Gap (pp)")

    plt.title(
        "Neural Network - Effect of Epochs on Overfitting"
    )

    plt.legend()

    save_graph("epochs_generalization_gap.png")

    # ==================== GRAPH 3 ====================
    # Validation metrics

    plt.figure(figsize=(11, 6))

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
            df["epochs"],
            df[metric] * 100,
            marker="o",
            label=label
        )

    plt.xlabel("Number of Epochs")

    plt.ylabel("Validation Score (%)")

    plt.title(
        "Neural Network - Validation Metrics vs Epochs"
    )

    plt.xticks(df["epochs"])

    plt.legend()

    plt.grid(alpha=0.3)

    save_graph("epochs_validation_metrics.png")

    # ==================== GRAPH 4 ====================
    # ROC-AUC vs generalization gap

    plt.figure(figsize=(10, 6))

    plt.scatter(
        df["overfitting_gap"] * 100,
        df["val_roc_auc"] * 100,
        s=100
    )

    for _, row in df.iterrows():

        plt.annotate(

            f"{int(row['epochs'])} epochs",

            (
                row["overfitting_gap"] * 100,
                row["val_roc_auc"] * 100
            ),

            xytext=(5, 6),

            textcoords="offset points"
        )

    plt.axvline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum accepted gap: 1.5 pp"
    )

    plt.xlabel("Generalization Gap (pp)")

    plt.ylabel("Validation ROC-AUC (%)")

    plt.title(
        "Epochs - Performance vs Generalization"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    save_graph("epochs_auc_vs_gap.png")

    # ==================== GRAPH 5 ====================
    # Training time

    plt.figure(figsize=(10, 6))

    bars = plt.bar(

        df["epochs"].astype(str),

        df["training_time"]
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    plt.xlabel("Number of Epochs")

    plt.ylabel("Average Training Time per Fold (s)")

    plt.title(
        "Neural Network - Training Time vs Epochs"
    )

    save_graph("epochs_training_time.png")


# ==================== DISPLAY CONFIGURATION ====================

def display_configuration(title, row):

    print("\n" + title)

    print("-" * 60)

    print(
        "Experiment:",
        row["Model"]
    )

    print(
        "Epochs:",
        int(row["epochs"])
    )

    print(
        "Dropout:",
        row["dropout"]
    )

    print(
        "Weight decay:",
        row["weight_decay"]
    )

    print(
        f"Training ROC-AUC: "
        f"{row['train_roc_auc']:.4%}"
    )

    print(
        f"Validation ROC-AUC: "
        f"{row['val_roc_auc']:.4%}"
    )

    print(
        f"Validation F1: "
        f"{row['val_f1']:.4%}"
    )

    print(
        f"Generalization gap: "
        f"{row['overfitting_gap'] * 100:.4f} pp"
    )

    print(
        f"Average training time: "
        f"{row['training_time']:.4f} seconds"
    )


# ==================== FINAL COMPARISON ====================

def display_comparison(df):

    print("\n" + "=" * 165)

    print(
        "NEURAL NETWORK EPOCH EXPERIMENTS "
        "- FINAL COMPARISON"
    )

    print("=" * 165)

    columns = [

        "Model",

        "epochs",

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

        "training_time",

        "time_reduction_pct"
    ]

    display_df = df[columns].copy()

    display_df["overfitting_gap"] *= 100

    display_df = display_df.rename(

        columns={

            "epochs": "Epochs",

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

            "training_time": "Fit Time (s)",

            "time_reduction_pct": "Time Reduction (%)"
        }
    )

    print(
        display_df.round(4).to_string(
            index=False
        )
    )

    # ==================== BEST VALIDATION AUC ====================

    best_auc = df.sort_values(

        ["val_roc_auc", "overfitting_gap"],

        ascending=[False, True]

    ).iloc[0]

    display_configuration(
        "BEST VALIDATION ROC-AUC",
        best_auc
    )

    # ==================== SMALLEST GAP ====================

    best_gap = df.sort_values(

        ["overfitting_gap", "val_roc_auc"],

        ascending=[True, False]

    ).iloc[0]

    display_configuration(
        "SMALLEST GENERALIZATION GAP",
        best_gap
    )

    # ==================== ACCEPTED CONFIGURATIONS ====================

    accepted = df.loc[
        df["accepted"]
    ]

    if accepted.empty:

        print(
            "\nNo configuration satisfies "
            "the 1.5 pp constraint yet."
        )

    else:

        best_accepted = accepted.sort_values(

            ["val_roc_auc", "overfitting_gap"],

            ascending=[False, True]

        ).iloc[0]

        display_configuration(
            "BEST ACCEPTED CONFIGURATION",
            best_accepted
        )

    # ==================== FASTEST CONFIGURATION ====================

    fastest = df.loc[
        df["training_time"].idxmin()
    ]

    display_configuration(
        "FASTEST CONFIGURATION",
        fastest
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
        "NEURAL NETWORK - EPOCH EXPERIMENTS"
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

    # ==================== REUSE BASELINE ====================

    baseline = load_baseline()

    comparison = [baseline]

    all_fold_results = load_baseline_folds()

    display_configuration(
        "CURRENT BASELINE",
        baseline
    )

    # ==================== EPOCH EXPERIMENTS ====================

    for experiment_number, epochs in EXPERIMENTS:

        name = (
            f"Experiment {experiment_number} - "
            f"{epochs} Epochs"
        )

        print("\n" + "=" * 90)

        print(name)

        print("=" * 90)

        print("Hidden layers:", HIDDEN_LAYERS)

        print("Dropout:", DROPOUT)

        print("Weight decay:", WEIGHT_DECAY)

        print("Epochs:", epochs)

        print("Learning rate:", LEARNING_RATE)

        print("Batch size:", BATCH_SIZE)

        model = build_nn(

            selected_features=all_features,

            class_weight="balanced",

            hidden_layers=HIDDEN_LAYERS,

            learning_rate=LEARNING_RATE,

            weight_decay=WEIGHT_DECAY,

            batch_size=BATCH_SIZE,

            epochs=epochs,

            dropout=DROPOUT,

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

        summary["hidden_layers"] = str(
            HIDDEN_LAYERS
        )

        summary["dropout"] = DROPOUT

        summary["weight_decay"] = WEIGHT_DECAY

        summary["epochs"] = epochs

        summary["learning_rate"] = LEARNING_RATE

        summary["batch_size"] = BATCH_SIZE

        comparison.append(summary)

        all_fold_results.extend(
            fold_rows
        )

        # Save progress after each experiment.

        save_results(comparison)

        pd.DataFrame(
            all_fold_results
        ).to_csv(

            FOLD_RESULTS_PATH,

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

    # ==================== EXECUTION SUMMARY ====================

    execution_time = (
        time.perf_counter() - execution_start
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