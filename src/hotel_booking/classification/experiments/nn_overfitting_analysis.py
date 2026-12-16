import argparse
import json
import time
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch

from ..tuning import nn_tuning_pipeline as single

from ..tuning import nn_multiobjective_tuning as multi

from ..models import NN_FEATURES

from ..nn_tuned import build_tuned_nn

from ..overfitting_analysis import (
    prepare_data,
    validate_features,
    evaluate_model
)


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_ROOT = ROOT / (
    "outputs/results/nn_overfitting_analysis"
)

MAX_GAP = 0.015

DEVICE = "cuda"

METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-Score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC"
}


# ==================== LOAD CONFIGURATIONS ====================

def trial_to_candidate(name, trial):

    return {
        "Model": name,
        "trial": trial.number,
        "parameters": trial.user_attrs["model_params"],
        "metrics": trial.user_attrs["metrics"]
    }


def load_candidates(
    single_study,
    single_fingerprint
):

    completed = multi.get_completed_trials(
        single_study
    )

    baseline = next(
        (
            trial
            for trial in completed
            if trial.params == single.BASELINE_TRIAL
        ),
        None
    )

    if baseline is None:

        raise RuntimeError(
            "Baseline trial was not found."
        )

    best_single = sorted(
        completed,
        key=multi.ranking_key
    )[0]

    accepted = sorted(
        [
            trial
            for trial in completed
            if multi.is_accepted(trial)
        ],
        key=multi.ranking_key
    )

    candidates = [
        trial_to_candidate(
            "NN Baseline",
            baseline
        ),

        trial_to_candidate(
            "NN Single Objective",
            best_single
        )
    ]

    if accepted:

        candidates.append(
            trial_to_candidate(
                "NN Best Accepted Single",
                accepted[0]
            )
        )

    multi_path = (
        multi.OUTPUT_DIR / "selected_candidate.json"
    )

    if multi_path.exists():

        with open(
            multi_path,
            encoding="utf-8"
        ) as file:

            selected = json.load(file)

        if (
            selected["single_objective_fingerprint"]
            != single_fingerprint
        ):

            raise RuntimeError(
                "Multi-objective results belong "
                "to a different study configuration."
            )

        _, expected_multi_fingerprint = (
            multi.get_multi_configuration(
                single_fingerprint
            )
        )

        if (
            selected["study_fingerprint"]
            != expected_multi_fingerprint
        ):

            raise RuntimeError(
                "Multi-objective configuration mismatch."
            )

        if selected["selected_features"] != NN_FEATURES:

            raise RuntimeError(
                "Multi-objective selected features mismatch."
            )

        model_name = "NN Multi Objective"

        if not selected["target_met"]:

            model_name += " (Partial)"

        candidates.append({
            "Model": model_name,
            "trial": selected["trial_number"],
            "parameters": selected["parameters"],
            "metrics": selected["metrics"]
        })

    else:

        print(
            "\nMulti-objective results are not available yet."
        )

        print(
            "Comparing the single-objective configurations only."
        )

    return candidates


# ==================== RECORDED RESULTS ====================

def get_recorded_results(candidates):

    rows = []

    for candidate in candidates:

        metrics = candidate["metrics"].copy()

        metrics["overfitting_gap"] = abs(
            metrics["train_roc_auc"]
            - metrics["val_roc_auc"]
        )

        row = {
            "Model": candidate["Model"],
            "Trial": candidate["trial"],
            "Features": len(NN_FEATURES),
            "evaluation_mode": "recorded"
        }

        row.update(metrics)

        rows.append(row)

    return pd.DataFrame(rows)


# ==================== REFIT CONFIGURATIONS ====================

def refit_candidates(
    candidates,
    X_train,
    y_train,
    splits
):

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    results = []

    all_folds = []

    cache = {}

    for candidate in candidates:

        name = candidate["Model"]

        params = candidate["parameters"]

        key = json.dumps(
            params,
            sort_keys=True
        )

        print("\n" + "=" * 90)

        print(name)

        print("=" * 90)

        print("Parameters:", params)

        if key in cache:

            metrics, folds = cache[key]

            print(
                "Identical configuration already evaluated. "
                "Reusing results."
            )

        else:

            model = build_tuned_nn(
                selected_features=NN_FEATURES,
                params=params,
                device=DEVICE,
                verbose=True
            )

            validate_features(
                model,
                NN_FEATURES
            )

            metrics, folds = evaluate_model(
                model,
                X_train,
                y_train,
                splits
            )

            metrics["overfitting_gap"] = abs(
                metrics["train_roc_auc"]
                - metrics["val_roc_auc"]
            )

            cache[key] = (
                metrics.copy(),
                pd.DataFrame(folds)
            )

        row = {
            "Model": name,
            "Trial": candidate["trial"],
            "Features": len(NN_FEATURES),
            "evaluation_mode": "refit"
        }

        row.update(metrics)

        results.append(row)

        fold_df = pd.DataFrame(folds).copy()

        fold_df["Model"] = name

        all_folds.append(fold_df)

    return (
        pd.DataFrame(results),
        pd.concat(all_folds, ignore_index=True)
    )


# ==================== GRAPH HELPER ====================

def save_graph(
    output_dir,
    filename
):

    plt.tight_layout()

    plt.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==================== METRIC COMPARISON GRAPHS ====================

def plot_metric_comparisons(
    df,
    output_dir
):

    positions = np.arange(len(df))

    width = 0.35

    for metric, label in METRICS.items():

        plt.figure(figsize=(12, 7))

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
            padding=3
        )

        plt.bar_label(
            val_bars,
            fmt="%.2f",
            padding=3
        )

        plt.xticks(
            positions,
            df["Model"],
            rotation=15,
            ha="right"
        )

        plt.ylabel(f"{label} (%)")

        plt.title(
            f"Neural Network - Training vs Validation {label}"
        )

        plt.ylim(0, 105)

        plt.legend()

        plt.grid(
            axis="y",
            alpha=0.2
        )

        save_graph(
            output_dir,
            f"{metric}_comparison.png"
        )


# ==================== GENERALIZATION GAP GRAPH ====================

def plot_generalization_gap(
    df,
    output_dir
):

    plt.figure(figsize=(12, 7))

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
        fmt="%.4f",
        padding=3
    )

    plt.axhline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum accepted gap: 1.5 pp"
    )

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.ylabel("Generalization Gap (pp)")

    plt.title(
        "Neural Network - Overfitting Comparison"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.2
    )

    save_graph(
        output_dir,
        "generalization_gap.png"
    )


# ==================== AUC VS GAP GRAPH ====================

def plot_auc_vs_gap(
    df,
    output_dir
):

    plt.figure(figsize=(12, 7))

    for _, row in df.iterrows():

        plt.scatter(
            row["overfitting_gap"] * 100,
            row["val_roc_auc"] * 100,
            s=130,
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
        "Neural Network - Performance vs Generalization"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    save_graph(
        output_dir,
        "auc_vs_gap.png"
    )


# ==================== TRAINING TIME GRAPH ====================

def plot_training_time(
    df,
    output_dir,
    refit
):

    plt.figure(figsize=(12, 7))

    bars = plt.bar(
        df["Model"],
        df["training_time"]
    )

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.ylabel("Average Fit Time (s)")

    title = (
        "NN - Sequential Refit Training Times"
        if refit
        else "NN - Previously Recorded Training Times"
    )

    plt.title(title)

    plt.grid(
        axis="y",
        alpha=0.2
    )

    save_graph(
        output_dir,
        "training_time.png"
    )


# ==================== DISPLAY RESULTS ====================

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

    print("NEURAL NETWORK - OVERFITTING ANALYSIS")

    print("=" * 160)

    print(
        display_df.round(4).to_string(
            index=False
        )
    )

    print("\nDETAILED METRIC COMPARISON")

    print("-" * 100)

    for _, row in df.iterrows():

        print("\n" + row["Model"])

        for metric, label in METRICS.items():

            train = row[f"train_{metric}"]

            val = row[f"val_{metric}"]

            gap = (train - val) * 100

            print(
                f"{label:12s} | "
                f"Train: {train:.4%} | "
                f"Validation: {val:.4%} | "
                f"Signed gap: {gap:.4f} pp"
            )

        print(
            f"Absolute ROC-AUC gap: "
            f"{row['overfitting_gap'] * 100:.4f} pp"
        )

        print(
            "Constraint:",
            "PASSED" if row["accepted"] else "FAILED"
        )

    accepted = df.loc[df["accepted"]]

    print("\nBEST ACCEPTED CONFIGURATION")

    print("-" * 80)

    if accepted.empty:

        print("No configuration satisfies the constraint.")

        return

    best = accepted.sort_values(
        ["val_roc_auc", "overfitting_gap"],
        ascending=[False, True]
    ).iloc[0]

    print("Model:", best["Model"])

    print(
        f"Validation ROC-AUC: "
        f"{best['val_roc_auc']:.4%}"
    )

    print(
        f"Generalization gap: "
        f"{best['overfitting_gap'] * 100:.4f} pp"
    )


# ==================== MAIN PIPELINE ====================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--refit",
        action="store_true",
        help="Retrain distinct model configurations."
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    mode = "refit" if args.refit else "recorded"

    output_dir = OUTPUT_ROOT / mode

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 100)

    print("NEURAL NETWORK - OVERFITTING ANALYSIS")

    print("=" * 100)

    print("Mode:", mode)

    # ==================== PREPARE AND VERIFY DATA ====================

    (
        dataset,
        group_features,
        X_train,
        y_train,
        splits
    ) = prepare_data()

    single_study, single_fingerprint = (
        multi.load_verified_single_study(
            dataset,
            group_features,
            X_train,
            y_train,
            splits
        )
    )

    candidates = load_candidates(
        single_study,
        single_fingerprint
    )

    # ==================== EVALUATE CONFIGURATIONS ====================

    if args.refit:

        df, fold_df = refit_candidates(
            candidates,
            X_train,
            y_train,
            splits
        )

        fold_df.to_csv(
            output_dir / "fold_results.csv",
            index=False
        )

    else:

        df = get_recorded_results(
            candidates
        )

    # ==================== CALCULATE GENERALIZATION GAPS ====================

    for metric in METRICS:

        df[f"gap_{metric}"] = (
            df[f"train_{metric}"]
            - df[f"val_{metric}"]
        )

    df["overfitting_gap"] = df[
        "gap_roc_auc"
    ].abs()

    df["accepted"] = (
        df["overfitting_gap"] <= MAX_GAP
    )

    baseline = df.iloc[0]

    df["auc_change_pp"] = (
        df["val_roc_auc"]
        - baseline["val_roc_auc"]
    ) * 100

    df["gap_reduction_pp"] = (
        baseline["overfitting_gap"]
        - df["overfitting_gap"]
    ) * 100

    df.to_csv(
        output_dir / "overfitting_comparison.csv",
        index=False
    )

    with open(
        output_dir / "model_configurations.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            candidates,
            file,
            indent=4
        )

    # ==================== DISPLAY AND GRAPHS ====================

    display_comparison(df)

    plot_metric_comparisons(
        df,
        output_dir
    )

    plot_generalization_gap(
        df,
        output_dir
    )

    plot_auc_vs_gap(
        df,
        output_dir
    )

    plot_training_time(
        df,
        output_dir,
        args.refit
    )

    duration = time.perf_counter() - start_time

    print("\n" + "=" * 100)

    print("EXECUTION SUMMARY")

    print("=" * 100)

    print(
        f"Total execution time: "
        f"{duration:.2f} seconds"
    )

    print("\nResults saved to:")

    print(output_dir)


if __name__ == "__main__":

    main()