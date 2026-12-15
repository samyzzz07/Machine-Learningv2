import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import cross_validate

from ..nn_model import build_nn

from ..overfitting_analysis import (
    prepare_data,
    validate_features,
    SCORING
)


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / (
    "outputs/results/nn_baseline"
)

DEVICE = "cuda"


# ==================== EVALUATE BASELINE ====================

def evaluate_nn(
    name,
    model,
    X_train,
    y_train,
    splits
):

    print("\n" + "=" * 90)

    print(name)

    print("=" * 90)

    start = time.perf_counter()

    results = cross_validate(

        model,

        X_train,

        y_train,

        cv=splits,

        scoring=SCORING,

        return_train_score=True,

        n_jobs=1,

        error_score="raise",

        verbose=2
    )

    total_duration = (
        time.perf_counter() - start
    )

    summary = {
        "Model": name
    }

    print("\n" + "-" * 80)

    print(

        f"{'Metric':<20}"

        f"{'Training':>15}"

        f"{'Validation':>15}"

        f"{'Gap (pp)':>15}"

        f"{'Val Std':>15}"
    )

    print("-" * 80)

    fold_rows = []

    for metric in SCORING:

        train_scores = results[
            f"train_{metric}"
        ]

        val_scores = results[
            f"test_{metric}"
        ]

        train_mean = float(
            train_scores.mean()
        )

        val_mean = float(
            val_scores.mean()
        )

        gap = train_mean - val_mean

        val_std = float(
            val_scores.std()
        )

        summary[f"train_{metric}"] = (
            train_mean
        )

        summary[f"val_{metric}"] = (
            val_mean
        )

        summary[f"gap_{metric}"] = gap

        summary[f"val_{metric}_std"] = (
            val_std
        )

        print(

            f"{metric.upper():<20}"

            f"{train_mean:>14.2%}"

            f"{val_mean:>14.2%}"

            f"{gap * 100:>15.3f}"

            f"{val_std * 100:>15.3f}"
        )

        for fold in range(len(splits)):

            fold_rows.append({

                "Model": name,

                "Fold": fold + 1,

                "Metric": metric,

                "Training": train_scores[fold],

                "Validation": val_scores[fold],

                "Gap": (

                    train_scores[fold]

                    - val_scores[fold]
                )
            })

    summary["overfitting_gap"] = abs(

        summary["train_roc_auc"]

        - summary["val_roc_auc"]
    )

    summary["training_time"] = float(
        results["fit_time"].mean()
    )

    summary["training_time_std"] = float(
        results["fit_time"].std()
    )

    summary["total_duration"] = (
        total_duration
    )

    print("-" * 80)

    print(

        f"Average training time: "

        f"{summary['training_time']:.4f} seconds"
    )

    print(

        f"Total experiment duration: "

        f"{total_duration:.2f} seconds"
    )

    return summary, fold_rows


# ==================== MAIN PIPELINE ====================

def main():

    execution_start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 90)

    print(
        "NEURAL NETWORK BASELINE EXPERIMENTS"
    )

    print("=" * 90)

    # ==================== GPU VERIFICATION ====================

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this experiment."
        )

    print(
        "PyTorch:",
        torch.__version__
    )

    print(
        "CUDA:",
        torch.version.cuda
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

    print(
        "\nTraining dataset:",
        X_train.shape
    )

    print(
        "Number of features:",
        len(all_features)
    )

    print(
        "Cross-validation folds:",
        len(splits)
    )

    # ==================== EXPERIMENTS ====================

    experiments = [

        (

            "NN - Full Features - Unbalanced",

            build_nn(

                selected_features=all_features,

                class_weight=None,

                device=DEVICE
            )
        ),

        (

            "NN - Full Features - Balanced",

            build_nn(

                selected_features=all_features,

                class_weight="balanced",

                device=DEVICE
            )
        )
    ]

    comparison = []

    all_fold_results = []

    for name, model in experiments:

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

        summary["features"] = (
            len(all_features)
        )

        comparison.append(
            summary
        )

        all_fold_results.extend(
            fold_rows
        )

        # Save progress after each experiment.

        pd.DataFrame(comparison).to_csv(

            OUTPUT_DIR / "nn_baseline_comparison.csv",

            index=False
        )

        pd.DataFrame(all_fold_results).to_csv(

            OUTPUT_DIR / "nn_fold_results.csv",

            index=False
        )

    # ==================== FINAL COMPARISON ====================

    comparison_df = pd.DataFrame(
        comparison
    )

    print("\n" + "=" * 130)

    print(
        "NEURAL NETWORK BASELINE COMPARISON"
    )

    print("=" * 130)

    columns = [

        "Model",

        "features",

        "val_accuracy",

        "val_precision",

        "val_recall",

        "val_f1",

        "val_roc_auc",

        "val_pr_auc",

        "overfitting_gap",

        "training_time"
    ]

    display_df = comparison_df[
        columns
    ].copy()

    display_df["overfitting_gap"] *= 100

    display_df = display_df.rename(

        columns={

            "features": "Features",

            "val_accuracy": "Accuracy",

            "val_precision": "Precision",

            "val_recall": "Recall",

            "val_f1": "F1",

            "val_roc_auc": "ROC-AUC",

            "val_pr_auc": "PR-AUC",

            "overfitting_gap": "Gap (pp)",

            "training_time": "Fit Time (s)"
        }
    )

    print(

        display_df.round(4).to_string(

            index=False
        )
    )

    execution_time = (

        time.perf_counter()

        - execution_start
    )

    print(

        f"\nTotal execution time: "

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