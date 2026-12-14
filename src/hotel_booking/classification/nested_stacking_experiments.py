import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from .preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from .data_split import split_data
from .overfitting_analysis import validate_features

from .models import (
    HGB_FEATURES,
    RF_FEATURES,
    LR_FEATURES,
    SVM_FEATURES,
    NN_FEATURES
)

from .hgb_tuned import build_final_hgb
from .rf_tuned import build_final_rf
from .lr_tuned import build_final_lr
from .svm_tuned import build_final_svm
from .nn_final import build_final_nn


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = ROOT / (
    "outputs/results/nested_stacking_experiments"
)

OUTER_FOLDS = 3
INNER_FOLDS = 3

RANDOM_STATE = 42

MAX_GAP = 0.015

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc"
]


# ==================== STACKING COMBINATIONS ====================

COMBINATIONS = {
    "Exp 1 - HGB + RF": [
        "HGB", "RF"
    ],

    "Exp 2 - HGB + RF + LR": [
        "HGB", "RF", "LR"
    ],

    "Exp 3 - HGB + RF + SVM": [
        "HGB", "RF", "SVM"
    ],

    "Exp 4 - HGB + RF + NN": [
        "HGB", "RF", "NN"
    ],

    "Exp 5 - HGB + RF + SVM + NN": [
        "HGB", "RF", "SVM", "NN"
    ],

    "Exp 6 - All Five": [
        "HGB", "RF", "LR", "SVM", "NN"
    ]
}


# ==================== BASE MODEL BUILDERS ====================

def build_base_models():

    models = {
        "HGB": build_final_hgb(),

        "RF": build_final_rf(),

        "LR": build_final_lr(),

        "SVM": build_final_svm(),

        "NN": build_final_nn(
            device=DEVICE,
            verbose=False
        )
    }

    features = {
        "HGB": HGB_FEATURES,
        "RF": RF_FEATURES,
        "LR": LR_FEATURES,
        "SVM": SVM_FEATURES,
        "NN": NN_FEATURES
    }

    for name, model in models.items():

        validate_features(
            model,
            features[name]
        )

    return models


# ==================== META-MODEL ====================

def build_meta_model():

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )
    ])


# ==================== DATA PREPARATION ====================

def prepare_data():

    df = MakeClassificationCSV(
        include_additional=True
    )

    group_features = [
        col
        for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    if df.shape[1] != 26:

        raise ValueError(
            "Expected 25 features and one target."
        )

    if len(group_features) != 22:

        raise ValueError(
            "Expected 22 original grouping features."
        )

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

    # The test set is not used in this experiment.

    return (
        X_train.reset_index(drop=True),
        y_train.reset_index(drop=True),
        groups_train.reset_index(drop=True)
    )


# ==================== CHECK GROUP SEPARATION ====================

def validate_split(
    groups,
    train_idx,
    val_idx
):

    train_groups = set(
        groups.iloc[train_idx]
    )

    val_groups = set(
        groups.iloc[val_idx]
    )

    overlap = train_groups & val_groups

    if overlap:

        raise ValueError(
            f"Group leakage detected: "
            f"{len(overlap)} overlapping groups."
        )


# ==================== PREDICTION SCORES ====================

def get_scores(model, X):

    # HGB, RF, LR and NN use probabilities.
    # SVM uses decision_function.

    if hasattr(model, "predict_proba"):

        scores = model.predict_proba(X)[:, 1]

    elif hasattr(model, "decision_function"):

        scores = model.decision_function(X)

    else:

        raise TypeError(
            "Model does not provide prediction scores."
        )

    scores = np.asarray(
        scores,
        dtype=float
    ).reshape(-1)

    if len(scores) != len(X):

        raise ValueError(
            "Incorrect prediction length."
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite prediction scores."
        )

    return scores


# ==================== CONVERT SCORES TO LABELS ====================

def get_predictions(model_name, scores):

    threshold = (
        0.0
        if model_name == "SVM"
        else 0.5
    )

    return (
        scores >= threshold
    ).astype(int)


# ==================== COMPUTE METRICS ====================

def compute_metrics(
    y_true,
    scores,
    predictions
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true,
            scores
        ),

        "pr_auc": average_precision_score(
            y_true,
            scores
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# ==================== CREATE INNER CV SPLITS ====================

def create_inner_splits(
    X,
    y,
    groups
):

    cv = StratifiedGroupKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(
        cv.split(
            X,
            y,
            groups
        )
    )

    coverage = np.zeros(
        len(X),
        dtype=int
    )

    for train_idx, val_idx in splits:

        validate_split(
            groups,
            train_idx,
            val_idx
        )

        coverage[val_idx] += 1

    if not np.all(coverage == 1):

        raise ValueError(
            "Invalid inner OOF coverage."
        )

    return splits


# ==================== TRAIN BASE MODEL ====================

def evaluate_base_model(
    name,
    model,
    X_outer_train,
    y_outer_train,
    X_outer_val,
    inner_splits
):

    oof_scores = np.full(
        len(X_outer_train),
        np.nan
    )

    inner_fit_time = 0.0

    # Create inner OOF predictions.

    for fold, (train_idx, val_idx) in enumerate(
        inner_splits,
        start=1
    ):

        print(
            f"    {name} | Inner fold "
            f"{fold}/{INNER_FOLDS}",
            flush=True
        )

        inner_model = clone(model)

        start = time.perf_counter()

        inner_model.fit(
            X_outer_train.iloc[train_idx],
            y_outer_train.iloc[train_idx]
        )

        inner_fit_time += (
            time.perf_counter() - start
        )

        oof_scores[val_idx] = get_scores(
            inner_model,
            X_outer_train.iloc[val_idx]
        )

        del inner_model

    if not np.isfinite(oof_scores).all():

        raise ValueError(
            f"Incomplete OOF predictions for {name}."
        )

    # Refit base model on complete outer training set.

    print(
        f"    {name} | Outer training refit",
        flush=True
    )

    outer_model = clone(model)

    start = time.perf_counter()

    outer_model.fit(
        X_outer_train,
        y_outer_train
    )

    outer_fit_time = (
        time.perf_counter() - start
    )

    train_scores = get_scores(
        outer_model,
        X_outer_train
    )

    val_scores = get_scores(
        outer_model,
        X_outer_val
    )

    del outer_model

    return {
        "oof": oof_scores,

        "train": train_scores,

        "val": val_scores,

        "outer_fit_time": outer_fit_time,

        "total_fit_time": (
            inner_fit_time
            + outer_fit_time
        )
    }


# ==================== BUILD FOLD RESULTS ====================

def create_fold_row(
    name,
    model_type,
    members,
    fold,
    train_metrics,
    val_metrics,
    fit_time
):

    row = {
        "Model": name,

        "Type": model_type,

        "Members": " + ".join(members),

        "Base Models": len(members),

        "Fold": fold,

        "training_time": fit_time
    }

    for metric in METRICS:

        row[f"train_{metric}"] = (
            train_metrics[metric]
        )

        row[f"val_{metric}"] = (
            val_metrics[metric]
        )

        row[f"gap_{metric}"] = (
            train_metrics[metric]
            - val_metrics[metric]
        )

    for key in ["TN", "FP", "FN", "TP"]:

        row[f"val_{key}"] = (
            val_metrics[key]
        )

    return row


# ==================== SINGLE CLASSIFIER REFERENCE ====================

def evaluate_individual_models(
    fold,
    base_results,
    y_outer_train,
    y_outer_val
):

    rows = []

    for name, result in base_results.items():

        train_predictions = get_predictions(
            name,
            result["train"]
        )

        val_predictions = get_predictions(
            name,
            result["val"]
        )

        train_metrics = compute_metrics(
            y_outer_train,
            result["train"],
            train_predictions
        )

        val_metrics = compute_metrics(
            y_outer_val,
            result["val"],
            val_predictions
        )

        rows.append(
            create_fold_row(
                name=f"{name} Tuned",
                model_type="Individual",
                members=[name],
                fold=fold,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                fit_time=result["outer_fit_time"]
            )
        )

        print(
            f"    {name} | "
            f"Validation AUC: "
            f"{val_metrics['roc_auc']:.4%}"
        )

    return rows


# ==================== EVALUATE STACKING COMBINATION ====================

def evaluate_stacking_combination(
    name,
    members,
    fold,
    base_results,
    y_outer_train,
    y_outer_val
):

    # Meta-model training data:
    # predictions generated by inner CV.

    meta_oof = np.column_stack([
        base_results[member]["oof"]
        for member in members
    ])

    # Predictions from base models refitted
    # on the complete outer training set.

    meta_train = np.column_stack([
        base_results[member]["train"]
        for member in members
    ])

    meta_val = np.column_stack([
        base_results[member]["val"]
        for member in members
    ])

    meta_model = build_meta_model()

    start = time.perf_counter()

    meta_model.fit(
        meta_oof,
        y_outer_train
    )

    meta_fit_time = (
        time.perf_counter() - start
    )

    train_scores = get_scores(
        meta_model,
        meta_train
    )

    val_scores = get_scores(
        meta_model,
        meta_val
    )

    train_predictions = (
        train_scores >= 0.5
    ).astype(int)

    val_predictions = (
        val_scores >= 0.5
    ).astype(int)

    train_metrics = compute_metrics(
        y_outer_train,
        train_scores,
        train_predictions
    )

    val_metrics = compute_metrics(
        y_outer_val,
        val_scores,
        val_predictions
    )

    # Estimate total fitting cost of this ensemble
    # if trained independently.

    total_fit_time = (
        sum(
            base_results[member]["total_fit_time"]
            for member in members
        )
        + meta_fit_time
    )

    row = create_fold_row(
        name=name,
        model_type="Stacking",
        members=members,
        fold=fold,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        fit_time=total_fit_time
    )

    # Diagnostic: meta-model score on its actual
    # inner OOF training representation.

    row["meta_oof_train_auc"] = roc_auc_score(
        y_outer_train,
        get_scores(meta_model, meta_oof)
    )

    coefficients = (
        meta_model
        .named_steps["classifier"]
        .coef_[0]
    )

    weights = {
        "Model": name,

        "Fold": fold,

        **{
            member: float(weight)
            for member, weight
            in zip(members, coefficients)
        }
    }

    print(
        f"    {name} | "
        f"Train AUC: {train_metrics['roc_auc']:.4%} | "
        f"Val AUC: {val_metrics['roc_auc']:.4%} | "
        f"Gap: "
        f"{abs(row['gap_roc_auc']) * 100:.4f} pp"
    )

    return row, weights


# ==================== SUMMARIZE CV RESULTS ====================

def summarize_results(fold_df):

    rows = []

    for name, group in fold_df.groupby(
        "Model",
        sort=False
    ):

        row = {
            "Model": name,

            "Type": group["Type"].iloc[0],

            "Members": group["Members"].iloc[0],

            "Base Models": int(
                group["Base Models"].iloc[0]
            ),

            "Completed Folds": len(group)
        }

        for metric in METRICS:

            train_values = group[
                f"train_{metric}"
            ]

            val_values = group[
                f"val_{metric}"
            ]

            row[f"train_{metric}"] = float(
                train_values.mean()
            )

            row[f"val_{metric}"] = float(
                val_values.mean()
            )

            row[f"train_{metric}_std"] = float(
                train_values.std(ddof=0)
            )

            row[f"val_{metric}_std"] = float(
                val_values.std(ddof=0)
            )

            row[f"gap_{metric}"] = (
                row[f"train_{metric}"]
                - row[f"val_{metric}"]
            )

        row["overfitting_gap"] = abs(
            row["train_roc_auc"]
            - row["val_roc_auc"]
        )

        row["gap_pp"] = (
            row["overfitting_gap"] * 100
        )

        row["accepted"] = (
            len(group) == OUTER_FOLDS
            and row["overfitting_gap"] <= MAX_GAP
        )

        row["training_time"] = float(
            group["training_time"].mean()
        )

        for key in ["TN", "FP", "FN", "TP"]:

            row[f"CV_{key}"] = int(
                group[f"val_{key}"].sum()
            )

        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        ["val_roc_auc", "overfitting_gap"],
        ascending=[False, True]
    ).reset_index(drop=True)


# ==================== SAVE PROGRESS ====================

def save_progress(
    fold_rows,
    weight_rows
):

    fold_df = pd.DataFrame(fold_rows)

    fold_df.to_csv(
        OUTPUT_DIR / "fold_results.csv",
        index=False
    )

    pd.DataFrame(weight_rows).to_csv(
        OUTPUT_DIR / "meta_model_coefficients.csv",
        index=False
    )

    summary = summarize_results(
        fold_df
    )

    summary.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    return summary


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

def plot_results(df):

    labels = df["Model"]

    x = np.arange(len(df))

    # Graph 1: Train vs validation ROC-AUC

    plt.figure(figsize=(17, 8))

    width = 0.35

    train_bars = plt.bar(
        x - width / 2,
        df["train_roc_auc"] * 100,
        width,
        label="Training"
    )

    val_bars = plt.bar(
        x + width / 2,
        df["val_roc_auc"] * 100,
        width,
        label="Validation"
    )

    plt.bar_label(
        train_bars,
        fmt="%.2f",
        fontsize=8
    )

    plt.bar_label(
        val_bars,
        fmt="%.2f",
        fontsize=8
    )

    plt.xticks(
        x,
        labels,
        rotation=25,
        ha="right"
    )

    plt.ylabel("ROC-AUC (%)")

    plt.title(
        "Individual Models vs Nested Stacking"
    )

    plt.ylim(0, 105)

    plt.legend()

    plt.grid(axis="y", alpha=0.2)

    save_graph(
        "roc_auc_comparison.png"
    )

    # Graph 2: Generalization gap

    plt.figure(figsize=(16, 8))

    colors = [
        "seagreen"
        if accepted
        else "firebrick"
        for accepted in df["accepted"]
    ]

    bars = plt.bar(
        labels,
        df["gap_pp"],
        color=colors
    )

    plt.bar_label(
        bars,
        fmt="%.3f"
    )

    plt.axhline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum gap: 1.5 pp"
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.ylabel("Absolute ROC-AUC Gap (pp)")

    plt.title(
        "Individual Models vs Stacking - Overfitting"
    )

    plt.legend()

    plt.grid(axis="y", alpha=0.2)

    save_graph(
        "generalization_gap.png"
    )

    # Graph 3: Performance vs generalization

    plt.figure(figsize=(13, 8))

    for _, row in df.iterrows():

        plt.scatter(
            row["gap_pp"],
            row["val_roc_auc"] * 100,
            s=110,
            marker=(
                "D"
                if row["Type"] == "Stacking"
                else "o"
            ),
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
        "Predictive Performance vs Generalization"
    )

    plt.legend(fontsize=8)

    plt.grid(alpha=0.3)

    save_graph(
        "auc_vs_gap.png"
    )

    # Graph 4: Validation metrics

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc"
    ]:

        plt.figure(figsize=(15, 7))

        bars = plt.bar(
            labels,
            df[f"val_{metric}"] * 100
        )

        plt.bar_label(
            bars,
            fmt="%.2f",
            fontsize=9
        )

        plt.xticks(
            rotation=25,
            ha="right"
        )

        plt.ylabel(
            f"{metric.upper()} (%)"
        )

        plt.title(
            f"Validation {metric.upper()} Comparison"
        )

        plt.ylim(0, 105)

        plt.grid(axis="y", alpha=0.2)

        save_graph(
            f"{metric}_comparison.png"
        )


# ==================== FINAL MODEL SELECTION ====================

def select_best_models(df):

    accepted = df.loc[
        df["accepted"]
    ]

    individual = accepted.loc[
        accepted["Type"] == "Individual"
    ]

    stacking = accepted.loc[
        accepted["Type"] == "Stacking"
    ]

    def get_best(candidates):

        if candidates.empty:

            return None

        best = candidates.sort_values(
            ["val_roc_auc", "overfitting_gap"],
            ascending=[False, True]
        ).iloc[0]

        return {
            "model": best["Model"],

            "members": best["Members"],

            "validation_roc_auc": float(
                best["val_roc_auc"]
            ),

            "validation_f1": float(
                best["val_f1"]
            ),

            "generalization_gap": float(
                best["overfitting_gap"]
            ),

            "training_time": float(
                best["training_time"]
            )
        }

    best_individual = get_best(
        individual
    )

    best_stacking = get_best(
        stacking
    )

    best_overall = get_best(
        accepted
    )

    selection = {
        "maximum_gap": MAX_GAP,

        "best_individual": best_individual,

        "best_stacking": best_stacking,

        "best_overall": best_overall
    }

    with open(
        OUTPUT_DIR / "selection_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selection,
            file,
            indent=4
        )

    for title, best in [
        ("BEST ACCEPTED INDIVIDUAL", best_individual),
        ("BEST ACCEPTED STACKING", best_stacking),
        ("BEST ACCEPTED OVERALL", best_overall)
    ]:

        print("\n" + "=" * 80)

        print(title)

        print("=" * 80)

        if best is None:

            print(
                "No configuration satisfies "
                "the generalization constraint."
            )

            continue

        print("Model:", best["model"])

        print("Members:", best["members"])

        print(
            f"Validation ROC-AUC: "
            f"{best['validation_roc_auc']:.4%}"
        )

        print(
            f"Validation F1: "
            f"{best['validation_f1']:.4%}"
        )

        print(
            f"Generalization gap: "
            f"{best['generalization_gap'] * 100:.4f} pp"
        )

    return selection


# ==================== MAIN PIPELINE ====================

def main():

    start_time = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if DEVICE == "cuda" and not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    print("=" * 100)

    print(
        "NESTED GROUP-AWARE STACKING EXPERIMENTS"
    )

    print("=" * 100)

    print("Outer folds:", OUTER_FOLDS)

    print("Inner folds:", INNER_FOLDS)

    print("Stacking combinations:", len(COMBINATIONS))

    print("Maximum accepted gap:", MAX_GAP)

    print("NN training device:", DEVICE)

    X_train, y_train, groups_train = prepare_data()

    base_models = build_base_models()

    outer_cv = StratifiedGroupKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    outer_splits = list(
        outer_cv.split(
            X_train,
            y_train,
            groups_train
        )
    )

    fold_rows = []

    weight_rows = []

    outer_coverage = np.zeros(
        len(X_train),
        dtype=int
    )

    # ==================== OUTER CV ====================

    for fold, (train_idx, val_idx) in enumerate(
        outer_splits,
        start=1
    ):

        print("\n" + "=" * 100)

        print(
            f"OUTER FOLD {fold}/{OUTER_FOLDS}"
        )

        print("=" * 100)

        validate_split(
            groups_train,
            train_idx,
            val_idx
        )

        outer_coverage[val_idx] += 1

        X_outer_train = (
            X_train.iloc[train_idx]
            .reset_index(drop=True)
        )

        y_outer_train = (
            y_train.iloc[train_idx]
            .reset_index(drop=True)
        )

        groups_outer_train = (
            groups_train.iloc[train_idx]
            .reset_index(drop=True)
        )

        X_outer_val = (
            X_train.iloc[val_idx]
            .reset_index(drop=True)
        )

        y_outer_val = (
            y_train.iloc[val_idx]
            .reset_index(drop=True)
        )

        print(
            "Outer training samples:",
            len(X_outer_train)
        )

        print(
            "Outer validation samples:",
            len(X_outer_val)
        )

        inner_splits = create_inner_splits(
            X_outer_train,
            y_outer_train,
            groups_outer_train
        )

        # Train each base model once per required
        # inner fold, then once on outer training.

        base_results = {}

        for name, model in base_models.items():

            print("\nTraining base model:", name)

            base_results[name] = evaluate_base_model(
                name,
                model,
                X_outer_train,
                y_outer_train,
                X_outer_val,
                inner_splits
            )

        # Evaluate individual references.

        print("\nINDIVIDUAL CLASSIFIER RESULTS")

        fold_rows.extend(
            evaluate_individual_models(
                fold,
                base_results,
                y_outer_train,
                y_outer_val
            )
        )

        # Reuse predictions for every combination.

        print("\nSTACKING EXPERIMENT RESULTS")

        for name, members in COMBINATIONS.items():

            row, weights = (
                evaluate_stacking_combination(
                    name,
                    members,
                    fold,
                    base_results,
                    y_outer_train,
                    y_outer_val
                )
            )

            fold_rows.append(row)

            weight_rows.append(weights)

        save_progress(
            fold_rows,
            weight_rows
        )

        print(
            f"\nOuter fold {fold} completed."
        )

    if not np.all(outer_coverage == 1):

        raise ValueError(
            "Invalid outer validation coverage."
        )

    # ==================== FINAL COMPARISON ====================

    df = save_progress(
        fold_rows,
        weight_rows
    )

    columns = [
        "Model",
        "Base Models",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "train_roc_auc",
        "val_roc_auc",
        "val_pr_auc",
        "gap_pp",
        "training_time",
        "accepted"
    ]

    print("\n" + "=" * 160)

    print(
        "FINAL NESTED STACKING COMPARISON"
    )

    print("=" * 160)

    print(
        df[columns]
        .round(4)
        .to_string(index=False)
    )

    stacking_df = df.loc[
        df["Type"] == "Stacking"
    ]

    stacking_df.to_csv(
        OUTPUT_DIR / "stacking_comparison.csv",
        index=False
    )

    stacking_df.loc[
        stacking_df["accepted"]
    ].to_csv(
        OUTPUT_DIR / "accepted_stacking_models.csv",
        index=False
    )

    select_best_models(df)

    plot_results(df)

    duration = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 100)

    print("EXECUTION SUMMARY")

    print("=" * 100)

    print(
        "Individual models:",
        len(base_models)
    )

    print(
        "Stacking experiments:",
        len(COMBINATIONS)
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

    return df


if __name__ == "__main__":

    main()