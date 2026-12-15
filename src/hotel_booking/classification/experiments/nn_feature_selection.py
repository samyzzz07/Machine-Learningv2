import time
import json
from pathlib import Path

import pandas as pd
import numpy as np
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

OUTPUT_DIR = ROOT / "outputs/results/nn_feature_selection"

IMPORTANCE_PATH = ROOT / (
    "outputs/figures/classification/"
    "neural_network_importance.csv"
)

BASELINE_PATH = ROOT / (
    "outputs/results/nn_epochs/"
    "nn_epoch_comparison.csv"
)

BASELINE_FOLDS_PATH = ROOT / (
    "outputs/results/nn_epochs/"
    "nn_epoch_fold_results.csv"
)

COMPARISON_PATH = (
    OUTPUT_DIR / "nn_feature_selection_comparison.csv"
)

FOLD_RESULTS_PATH = (
    OUTPUT_DIR / "nn_feature_selection_fold_results.csv"
)

FEATURE_COUNTS = [22, 20, 18, 15, 12, 10]

HIDDEN_LAYERS = (128, 64, 32)
DROPOUT = 0.6
WEIGHT_DECAY = 0.01
EPOCHS = 12
LEARNING_RATE = 0.001
BATCH_SIZE = 512
DEVICE = "cuda"

MAX_GAP = 0.015


# ==================== LOAD FEATURE RANKING ====================

def load_feature_ranking(all_features):

    importance_df = pd.read_csv(IMPORTANCE_PATH)

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False,
        kind="stable"
    )

    ranked_features = importance_df["Feature"].tolist()

    if len(ranked_features) != len(all_features):
        raise ValueError(
            "Unexpected number of ranked features."
        )

    if set(ranked_features) != set(all_features):
        raise ValueError(
            "Importance features do not match dataset features."
        )

    return ranked_features


# ==================== LOAD BASELINE ====================

def load_baseline(all_features):

    df = pd.read_csv(BASELINE_PATH)

    baseline = df.loc[
        (df["epochs"] == EPOCHS)
        &
        np.isclose(df["dropout"], DROPOUT)
        &
        np.isclose(df["weight_decay"], WEIGHT_DECAY)
    ]

    if len(baseline) != 1:
        raise ValueError(
            "Expected exactly one regularized baseline."
        )

    summary = baseline.iloc[0].to_dict()

    summary["Model"] = "Experiment 1 - Baseline"

    summary["features"] = len(all_features)

    summary["selected_features"] = json.dumps(
        all_features
    )

    summary["removed_features"] = json.dumps([])

    return summary


# ==================== LOAD BASELINE FOLDS ====================

def load_baseline_folds():

    folds = pd.read_csv(BASELINE_FOLDS_PATH)

    folds = folds.loc[
        folds["Model"] == "Experiment 18 - 12 Epochs"
    ].copy()

    if folds.empty:
        raise ValueError(
            "Regularized baseline fold results not found."
        )

    folds["Model"] = "Experiment 1 - Baseline"

    folds["features"] = 25

    return folds.to_dict(orient="records")


# ==================== SAVE RESULTS ====================

def save_results(comparison):

    df = pd.DataFrame(comparison)

    df = df.sort_values(
        "features",
        ascending=False
    ).reset_index(drop=True)

    baseline = df.loc[
        df["features"] == 25
    ].iloc[0]

    df["removed_count"] = 25 - df["features"]

    df["auc_change_pp"] = (
        df["val_roc_auc"]
        - baseline["val_roc_auc"]
    ) * 100

    df["gap_reduction_pp"] = (
        baseline["overfitting_gap"]
        - df["overfitting_gap"]
    ) * 100

    df["f1_change_pp"] = (
        df["val_f1"]
        - baseline["val_f1"]
    ) * 100

    df["accepted"] = (
        df["overfitting_gap"] <= MAX_GAP
    )

    df.to_csv(
        COMPARISON_PATH,
        index=False
    )

    return df


# ==================== GRAPH HELPER ====================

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

    df = df.sort_values(
        "features",
        ascending=False
    )

    # ==================== GRAPH 1 ====================
    # Training and validation ROC-AUC

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["features"],
        df["train_roc_auc"] * 100,
        marker="o",
        label="Training ROC-AUC"
    )

    plt.plot(
        df["features"],
        df["val_roc_auc"] * 100,
        marker="o",
        label="Validation ROC-AUC"
    )

    plt.xlabel("Number of Features")

    plt.ylabel("ROC-AUC (%)")

    plt.title(
        "Neural Network - Feature Selection"
    )

    plt.xticks(df["features"])

    plt.gca().invert_xaxis()

    plt.legend()

    plt.grid(alpha=0.3)

    save_graph("feature_selection_roc_auc.png")

    # ==================== GRAPH 2 ====================
    # Generalization gap

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        df["features"].astype(str),
        df["overfitting_gap"] * 100
    )

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    plt.axhline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum accepted gap: 1.5 pp"
    )

    plt.xlabel("Number of Features")

    plt.ylabel("Generalization Gap (pp)")

    plt.title(
        "Neural Network - Generalization Gap"
    )

    plt.legend()

    save_graph("feature_selection_gap.png")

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
            df["features"],
            df[metric] * 100,
            marker="o",
            label=label
        )

    plt.xlabel("Number of Features")

    plt.ylabel("Validation Score (%)")

    plt.title(
        "Neural Network - Validation Metrics"
    )

    plt.xticks(df["features"])

    plt.gca().invert_xaxis()

    plt.legend()

    plt.grid(alpha=0.3)

    save_graph("feature_selection_metrics.png")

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
            f"{int(row['features'])} features",
            (
                row["overfitting_gap"] * 100,
                row["val_roc_auc"] * 100
            ),
            xytext=(6, 6),
            textcoords="offset points"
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
        "Feature Selection - AUC vs Generalization"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    save_graph("feature_selection_auc_vs_gap.png")

    # ==================== GRAPH 5 ====================
    # Training time

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        df["features"].astype(str),
        df["training_time"]
    )

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    plt.xlabel("Number of Features")

    plt.ylabel("Average Fit Time (s)")

    plt.title(
        "Neural Network - Training Time"
    )

    save_graph("feature_selection_training_time.png")


# ==================== DISPLAY CONFIGURATION ====================

def display_configuration(title, row):

    print("\n" + title)

    print("-" * 70)

    print(
        "Experiment:",
        row["Model"]
    )

    print(
        "Number of features:",
        int(row["features"])
    )

    print(
        f"Accuracy: "
        f"{row['val_accuracy']:.4%}"
    )

    print(
        f"Precision: "
        f"{row['val_precision']:.4%}"
    )

    print(
        f"Recall: "
        f"{row['val_recall']:.4%}"
    )

    print(
        f"F1-score: "
        f"{row['val_f1']:.4%}"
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
        f"Validation PR-AUC: "
        f"{row['val_pr_auc']:.4%}"
    )

    print(
        f"Generalization gap: "
        f"{row['overfitting_gap'] * 100:.4f} pp"
    )

    print(
        f"Average fit time: "
        f"{row['training_time']:.4f} seconds"
    )

    print("\nSelected features:")

    for feature in json.loads(
        row["selected_features"]
    ):

        print("  -", feature)

    print("\nRemoved features:")

    removed = json.loads(
        row["removed_features"]
    )

    if not removed:

        print("  None")

    for feature in removed:

        print("  -", feature)


# ==================== FINAL COMPARISON ====================

def display_comparison(df):

    print("\n" + "=" * 160)

    print(
        "NEURAL NETWORK FEATURE SELECTION "
        "- FINAL COMPARISON"
    )

    print("=" * 160)

    columns = [
        "Model",
        "features",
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
        "accepted"
    ]

    display_df = df[columns].copy()

    display_df["overfitting_gap"] *= 100

    display_df = display_df.rename(

        columns={

            "features": "Features",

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

            "accepted": "Accepted"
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

    # ==================== FASTEST CONFIGURATION ====================

    fastest = df.loc[
        df["training_time"].idxmin()
    ]

    display_configuration(
        "FASTEST CONFIGURATION",
        fastest
    )

    # ==================== BEST ACCEPTED CONFIGURATION ====================

    accepted = df.loc[
        df["accepted"]
    ]

    selection_path = (
        OUTPUT_DIR / "selected_features.json"
    )

    if accepted.empty:

        print(
            "\nNo configuration satisfies "
            "the 1.5 pp constraint."
        )

        if selection_path.exists():
            selection_path.unlink()

        return

    best_accepted = accepted.sort_values(
        ["val_roc_auc", "overfitting_gap"],
        ascending=[False, True]
    ).iloc[0]

    display_configuration(
        "BEST ACCEPTED FEATURE CONFIGURATION",
        best_accepted
    )

    # ==================== SAVE SELECTED FEATURES ====================

    selection = {

        "experiment": best_accepted["Model"],

        "feature_count": int(
            best_accepted["features"]
        ),

        "selected_features": json.loads(
            best_accepted["selected_features"]
        ),

        "removed_features": json.loads(
            best_accepted["removed_features"]
        ),

        "validation_roc_auc": float(
            best_accepted["val_roc_auc"]
        ),

        "generalization_gap": float(
            best_accepted["overfitting_gap"]
        ),

        "hidden_layers": list(HIDDEN_LAYERS),

        "dropout": DROPOUT,

        "weight_decay": WEIGHT_DECAY,

        "epochs": EPOCHS,

        "learning_rate": LEARNING_RATE,

        "batch_size": BATCH_SIZE,

        "class_weight": "balanced"
    }

    with open(
        selection_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selection,
            file,
            indent=4
        )

    print("\nSelected feature configuration saved to:")

    print(selection_path)


# ==================== MAIN PIPELINE ====================

def main():

    execution_start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 90)

    print(
        "NEURAL NETWORK - FEATURE SELECTION EXPERIMENTS"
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

    # ==================== PREPARE DATA ====================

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

    # ==================== LOAD FEATURE RANKING ====================

    ranked_features = load_feature_ranking(
        all_features
    )

    print("\nFEATURE RANKING")

    print("-" * 60)

    for rank, feature in enumerate(
        ranked_features,
        start=1
    ):

        print(
            f"{rank:2d}. {feature}"
        )

    # ==================== REUSE BASELINE ====================

    baseline = load_baseline(
        all_features
    )

    comparison = [baseline]

    all_fold_results = load_baseline_folds()

    display_configuration(
        "REGULARIZED BASELINE",
        baseline
    )

    # ==================== FEATURE EXPERIMENTS ====================

    for experiment_number, feature_count in enumerate(
        FEATURE_COUNTS,
        start=2
    ):

        name = (
            f"Experiment {experiment_number} - "
            f"{feature_count} Features"
        )

        selected_features = (
            ranked_features[:feature_count]
        )

        removed_features = (
            ranked_features[feature_count:]
        )

        print("\n" + "=" * 90)

        print(name)

        print("=" * 90)

        print(
            "Number of selected features:",
            len(selected_features)
        )

        print(
            "Number of removed features:",
            len(removed_features)
        )

        print(
            "\nSelected features:",
            selected_features
        )

        print(
            "\nRemoved features:",
            removed_features
        )

        print("\nMODEL CONFIGURATION")

        print("-" * 60)

        print("Hidden layers:", HIDDEN_LAYERS)

        print("Dropout:", DROPOUT)

        print("Weight decay:", WEIGHT_DECAY)

        print("Epochs:", EPOCHS)

        print("Learning rate:", LEARNING_RATE)

        print("Batch size:", BATCH_SIZE)

        print("Class weight: Balanced")

        # ==================== BUILD MODEL ====================

        model = build_nn(

            selected_features=selected_features,

            class_weight="balanced",

            hidden_layers=HIDDEN_LAYERS,

            learning_rate=LEARNING_RATE,

            weight_decay=WEIGHT_DECAY,

            batch_size=BATCH_SIZE,

            epochs=EPOCHS,

            dropout=DROPOUT,

            device=DEVICE,

            verbose=True
        )

        validate_features(
            model,
            selected_features
        )

        # ==================== EVALUATE MODEL ====================

        summary, fold_rows = evaluate_nn(
            name,
            model,
            X_train,
            y_train,
            splits
        )

        # ==================== SAVE EXPERIMENT METADATA ====================

        summary.update({

            "features": feature_count,

            "hidden_layers": str(
                HIDDEN_LAYERS
            ),

            "dropout": DROPOUT,

            "weight_decay": WEIGHT_DECAY,

            "epochs": EPOCHS,

            "learning_rate": LEARNING_RATE,

            "batch_size": BATCH_SIZE,

            "selected_features": json.dumps(
                selected_features
            ),

            "removed_features": json.dumps(
                removed_features
            )
        })

        for row in fold_rows:

            row["features"] = feature_count

        comparison.append(summary)

        all_fold_results.extend(
            fold_rows
        )

        # ==================== SAVE PROGRESS ====================

        save_results(comparison)

        pd.DataFrame(
            all_fold_results
        ).to_csv(
            FOLD_RESULTS_PATH,
            index=False
        )

        print(
            f"\nExperiment {experiment_number} "
            "completed and saved successfully."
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
        "Total completed experiments:",
        len(comparison_df)
    )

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