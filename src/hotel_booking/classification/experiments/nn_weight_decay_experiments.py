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

OUTPUT_DIR = ROOT / (
    "outputs/results/nn_weight_decay"
)

DROPOUT_RESULTS_PATH = ROOT / (
    "outputs/results/nn_regularization/"
    "nn_dropout_comparison.csv"
)

DROPOUT_FOLDS_PATH = ROOT / (
    "outputs/results/nn_regularization/"
    "nn_dropout_fold_results.csv"
)

COMPARISON_PATH = (
    OUTPUT_DIR / "nn_weight_decay_comparison.csv"
)

FOLD_RESULTS_PATH = (
    OUTPUT_DIR / "nn_weight_decay_fold_results.csv"
)

EXPERIMENTS = [
    (8, 0.001),
    (9, 0.01),
    (10, 0.05),
    (11, 0.1)
]

BASELINE_WEIGHT_DECAY = 0.0001

DROPOUT = 0.6

HIDDEN_LAYERS = (128, 64, 32)

EPOCHS = 50

LEARNING_RATE = 0.001

BATCH_SIZE = 512

MAX_GAP = 0.015

DEVICE = "cuda"


# ==================== LOAD CURRENT BEST MODEL ====================

def load_baseline():

    if not DROPOUT_RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Previous dropout results were not found."
        )

    previous_results = pd.read_csv(
        DROPOUT_RESULTS_PATH
    )

    baseline = previous_results.loc[
        np.isclose(
            previous_results["dropout"],
            DROPOUT
        )
        &
        np.isclose(
            previous_results["weight_decay"],
            BASELINE_WEIGHT_DECAY
        )
    ]

    if len(baseline) != 1:

        raise ValueError(
            "Expected exactly one baseline configuration."
        )

    summary = baseline.iloc[0].to_dict()

    summary["Model"] = "Experiment 7 - Baseline"

    return summary


# ==================== LOAD BASELINE FOLD RESULTS ====================

def load_baseline_folds():

    if not DROPOUT_FOLDS_PATH.exists():
        raise FileNotFoundError(
            "Previous dropout fold results were not found."
        )

    folds = pd.read_csv(
        DROPOUT_FOLDS_PATH
    )

    folds = folds.loc[
        folds["Model"]
        == "Experiment 7 - Dropout 0.6"
    ].copy()

    if folds.empty:
        raise ValueError(
            "Experiment 7 fold results were not found."
        )

    folds["Model"] = "Experiment 7 - Baseline"

    return folds.to_dict(
        orient="records"
    )


# ==================== SAVE RESULTS ====================

def save_results(comparison):

    df = pd.DataFrame(comparison)

    df = df.sort_values(
        "weight_decay"
    ).reset_index(drop=True)

    baseline = df.loc[
        np.isclose(
            df["weight_decay"],
            BASELINE_WEIGHT_DECAY
        )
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

    df["accepted"] = (
        df["overfitting_gap"] <= MAX_GAP
    )

    df.to_csv(
        COMPARISON_PATH,
        index=False
    )

    return df


# ==================== VISUALIZATIONS ====================

def save_visualizations(df):

    # Graph 1: Training and validation ROC-AUC

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["weight_decay"],
        df["train_roc_auc"] * 100,
        marker="o",
        label="Training ROC-AUC"
    )

    plt.plot(
        df["weight_decay"],
        df["val_roc_auc"] * 100,
        marker="o",
        label="Validation ROC-AUC"
    )

    plt.xscale("log")

    plt.xlabel("Weight Decay")

    plt.ylabel("ROC-AUC (%)")

    plt.title(
        "Neural Network - Effect of Weight Decay on ROC-AUC"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "weight_decay_roc_auc.png",
        dpi=300
    )

    plt.close()

    # Graph 2: Generalization gap

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        df["weight_decay"].astype(str),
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

    plt.xlabel("Weight Decay")

    plt.ylabel("Generalization Gap (pp)")

    plt.title(
        "Neural Network - Effect of Weight Decay on Overfitting"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "weight_decay_generalization_gap.png",
        dpi=300
    )

    plt.close()

    # Graph 3: Validation metrics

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
            df["weight_decay"],
            df[metric] * 100,
            marker="o",
            label=label
        )

    plt.xscale("log")

    plt.xlabel("Weight Decay")

    plt.ylabel("Validation Score (%)")

    plt.title(
        "Neural Network - Validation Metrics vs Weight Decay"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "weight_decay_validation_metrics.png",
        dpi=300
    )

    plt.close()

    # Graph 4: ROC-AUC vs generalization gap

    plt.figure(figsize=(10, 6))

    plt.scatter(
        df["overfitting_gap"] * 100,
        df["val_roc_auc"] * 100,
        s=100
    )

    for _, row in df.iterrows():

        plt.annotate(
            f"WD={row['weight_decay']:g}",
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
        "Weight Decay - Performance vs Generalization"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "weight_decay_auc_vs_gap.png",
        dpi=300
    )

    plt.close()


# ==================== DISPLAY CONFIGURATION ====================

def display_configuration(title, row):

    print("\n" + title)

    print("-" * 60)

    print("Experiment:", row["Model"])

    print("Weight decay:", row["weight_decay"])

    print("Dropout:", row["dropout"])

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


# ==================== FINAL COMPARISON ====================

def display_comparison(df):

    print("\n" + "=" * 160)

    print(
        "NEURAL NETWORK WEIGHT DECAY EXPERIMENTS "
        "- FINAL COMPARISON"
    )

    print("=" * 160)

    columns = [
        "Model",
        "weight_decay",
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
    ]

    display_df = df[columns].copy()

    display_df["overfitting_gap"] *= 100

    display_df = display_df.rename(
        columns={
            "weight_decay": "Weight Decay",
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

    # Best validation ROC-AUC

    best_auc = df.sort_values(
        ["val_roc_auc", "overfitting_gap"],
        ascending=[False, True]
    ).iloc[0]

    display_configuration(
        "BEST VALIDATION ROC-AUC",
        best_auc
    )

    # Smallest generalization gap

    best_gap = df.sort_values(
        ["overfitting_gap", "val_roc_auc"],
        ascending=[True, False]
    ).iloc[0]

    display_configuration(
        "SMALLEST GENERALIZATION GAP",
        best_gap
    )

    # Best configuration satisfying our constraint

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


# ==================== MAIN PIPELINE ====================

def main():

    execution_start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 90)

    print(
        "NEURAL NETWORK - WEIGHT DECAY EXPERIMENTS"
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

    # ==================== WEIGHT DECAY EXPERIMENTS ====================

    for experiment_number, weight_decay in EXPERIMENTS:

        name = (
            f"Experiment {experiment_number} - "
            f"Weight Decay {weight_decay:g}"
        )

        print("\n" + "=" * 90)

        print(name)

        print("=" * 90)

        print("Hidden layers:", HIDDEN_LAYERS)

        print("Dropout:", DROPOUT)

        print("Weight decay:", weight_decay)

        print("Epochs:", EPOCHS)

        print("Learning rate:", LEARNING_RATE)

        print("Batch size:", BATCH_SIZE)

        model = build_nn(
            selected_features=all_features,
            class_weight="balanced",
            hidden_layers=HIDDEN_LAYERS,
            learning_rate=LEARNING_RATE,
            weight_decay=weight_decay,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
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

        summary["weight_decay"] = weight_decay

        summary["epochs"] = EPOCHS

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
    