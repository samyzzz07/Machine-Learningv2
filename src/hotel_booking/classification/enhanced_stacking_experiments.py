
import time
import numpy as np
import pandas as pd

from sklearn import set_config
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from .nested_stacking_experiments import (
    ROOT,
    DEVICE,
    RANDOM_STATE,
    OUTER_FOLDS,
    INNER_FOLDS,
    prepare_data,
    build_base_models,
    create_inner_splits,
    validate_split,
    get_scores,
    evaluate_stacking_combination,
    summarize_results,
)

from .main_For_All import add_dr_variants

from .pca_lda_experiments import fit_pipeline_with_groups


# ==================== CONFIGURATION ====================

OUTPUT_DIR = (
    ROOT / "outputs/results/enhanced_stacking_experiments"
)

PREVIOUS_RESULTS = (
    ROOT
    / "outputs/results/nested_stacking_experiments"
    / "model_comparison.csv"
)

MAX_GAP = 0.02

COMBINATIONS = {

    "Exp 7 - Enhanced RF": [
        "HGB",
        "RF_LDA",
        "NN"
    ],

    "Exp 8 - Enhanced NN": [
        "HGB",
        "RF",
        "NN_PCA_LDA"
    ],

    "Exp 9 - Enhanced RF and NN": [
        "HGB",
        "RF_LDA",
        "NN_PCA_LDA"
    ],

    "Exp 10 - Enhanced All Five": [
        "HGB",
        "RF_LDA",
        "NN_PCA_LDA",
        "SVM",
        "LR_LDA"
    ]
}


# ==================== BUILD MODELS ====================

def build_enhanced_models():

    base = build_base_models()

    rf_variants = dict(
        add_dr_variants("RF", base["RF"])
    )

    nn_variants = dict(
        add_dr_variants("NN", base["NN"])
    )

    lr_variants = dict(
        add_dr_variants("LR", base["LR"])
    )

    models = {

        "HGB": base["HGB"],

        "RF": base["RF"],

        "NN": base["NN"],

        "RF_LDA": rf_variants[
            "RF + Orig+OOF-LDA"
        ],

        "NN_PCA_LDA": nn_variants[
            "NN + Orig+PCA+OOF-LDA"
        ],

        "LR_LDA": lr_variants[
            "LR + Orig+OOF-LDA"
        ],

        "SVM": base["SVM"]
    }

    # Ensure enhanced models receive the original
    # booking groups during LDA training.

    for name in ["RF_LDA", "NN_PCA_LDA", "LR_LDA"]:

        routing = models[name].get_metadata_routing()

        if "groups" not in routing.consumes(
            "fit", ["groups"]
        ):

            raise RuntimeError(
                f"{name} does not accept group metadata."
            )

    return models


# ==================== TRAIN BASE MODEL ====================

def evaluate_base_model_with_groups(
    name,
    model,
    X_train,
    y_train,
    groups_train,
    X_val,
    inner_splits
):

    oof_scores = np.full(
        len(X_train),
        np.nan
    )

    inner_fit_time = 0.0

    # Generate OOF predictions strictly inside
    # the current outer training fold.

    for fold, (tr_idx, va_idx) in enumerate(
        inner_splits,
        start=1
    ):

        validate_split(
            groups_train,
            tr_idx,
            va_idx
        )

        print(
            f"    {name} | Inner fold "
            f"{fold}/{INNER_FOLDS}",
            flush=True
        )

        inner_model = clone(model)

        start = time.perf_counter()

        fit_pipeline_with_groups(
            inner_model,
            X_train.iloc[tr_idx],
            y_train.iloc[tr_idx],
            groups_train.iloc[tr_idx]
        )

        inner_fit_time += (
            time.perf_counter() - start
        )

        oof_scores[va_idx] = get_scores(
            inner_model,
            X_train.iloc[va_idx]
        )

        del inner_model

    if not np.isfinite(oof_scores).all():

        raise ValueError(
            f"Incomplete OOF predictions for {name}."
        )

    # Refit on the complete outer training fold.

    print(
        f"    {name} | Outer training refit",
        flush=True
    )

    outer_model = clone(model)

    start = time.perf_counter()

    fit_pipeline_with_groups(
        outer_model,
        X_train,
        y_train,
        groups_train
    )

    outer_fit_time = (
        time.perf_counter() - start
    )

    train_scores = get_scores(
        outer_model,
        X_train
    )

    val_scores = get_scores(
        outer_model,
        X_val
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


# ==================== SELECTION RULE ====================

def apply_selection_rule(results):

    results = results.copy()

    results["overfitting_gap"] = (
        results["train_roc_auc"]
        - results["val_roc_auc"]
    ).abs()

    results["gap_pp"] = (
        results["overfitting_gap"] * 100
    )

    results["accepted"] = (

        (results["Completed Folds"] == OUTER_FOLDS)

        &

        (results["overfitting_gap"] <= MAX_GAP)

    )

    return results.sort_values(
        ["val_roc_auc", "overfitting_gap"],
        ascending=[False, True]
    ).reset_index(drop=True)


# ==================== SAVE RESULTS ====================

def save_progress(fold_rows, weight_rows):

    fold_df = pd.DataFrame(fold_rows)

    fold_df.to_csv(
        OUTPUT_DIR / "fold_results.csv",
        index=False
    )

    pd.DataFrame(weight_rows).to_csv(
        OUTPUT_DIR / "meta_model_coefficients.csv",
        index=False
    )

    summary = summarize_results(fold_df)

    # Replace the old 1.5 pp acceptance rule
    # with the new 2 pp rule.

    summary = apply_selection_rule(summary)

    summary.to_csv(
        OUTPUT_DIR / "enhanced_stacking_comparison.csv",
        index=False
    )

    return summary


# ==================== DISPLAY RESULTS ====================

def display_results(results):

    display = results.copy()

    display["Train AUC (%)"] = (
        display["train_roc_auc"] * 100
    )

    display["CV AUC (%)"] = (
        display["val_roc_auc"] * 100
    )

    display["F1 (%)"] = (
        display["val_f1"] * 100
    )

    columns = [

        "Model",
        "Train AUC (%)",
        "CV AUC (%)",
        "gap_pp",
        "F1 (%)",
        "accepted"

    ]

    print(
        display[columns]
        .round(4)
        .to_string(index=False)
    )


# ==================== MAIN ====================

def main():

    start = time.perf_counter()

    set_config(
        enable_metadata_routing=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not PREVIOUS_RESULTS.exists():

        raise FileNotFoundError(
            f"Previous stacking results not found: "
            f"{PREVIOUS_RESULTS}"
        )

    previous = pd.read_csv(
        PREVIOUS_RESULTS
    )

    previous = apply_selection_rule(
        previous
    )

    print("=" * 90)

    print(
        "ENHANCED NESTED STACKING EXPERIMENTS"
    )

    print("=" * 90)

    print("Outer folds:", OUTER_FOLDS)

    print("Inner folds:", INNER_FOLDS)

    print("Maximum gap:", MAX_GAP * 100, "pp")

    print("NN device:", DEVICE)

    print(
        "Stacking combinations:",
        len(COMBINATIONS)
    )

    # ==================== DATA ====================

    X_train, y_train, groups_train = prepare_data()

    models = build_enhanced_models()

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

    coverage = np.zeros(
        len(X_train),
        dtype=int
    )

    for tr_idx, va_idx in outer_splits:

        validate_split(
            groups_train,
            tr_idx,
            va_idx
        )

        coverage[va_idx] += 1

    if not np.all(coverage == 1):

        raise ValueError(
            "Incorrect outer validation coverage."
        )

    fold_rows = []

    weight_rows = []

    # ==================== NESTED CV ====================

    for fold, (tr_idx, va_idx) in enumerate(
        outer_splits,
        start=1
    ):

        print("\n" + "=" * 90)

        print(
            f"OUTER FOLD {fold}/{OUTER_FOLDS}"
        )

        print("=" * 90)

        X_outer_train = (
            X_train.iloc[tr_idx]
            .reset_index(drop=True)
        )

        y_outer_train = (
            y_train.iloc[tr_idx]
            .reset_index(drop=True)
        )

        groups_outer_train = (
            groups_train.iloc[tr_idx]
            .reset_index(drop=True)
        )

        X_outer_val = (
            X_train.iloc[va_idx]
            .reset_index(drop=True)
        )

        y_outer_val = (
            y_train.iloc[va_idx]
            .reset_index(drop=True)
        )

        inner_splits = create_inner_splits(
            X_outer_train,
            y_outer_train,
            groups_outer_train
        )

        base_results = {}

        # Each unique base model is trained once
        # per inner fold and once per outer refit.
        # Its predictions are shared by all
        # stacking combinations that require it.

        for name, model in models.items():

            print(
                f"\nTraining base model: {name}",
                flush=True
            )

            base_results[name] = (
                evaluate_base_model_with_groups(
                    name,
                    model,
                    X_outer_train,
                    y_outer_train,
                    groups_outer_train,
                    X_outer_val,
                    inner_splits
                )
            )

        # ==================== META-MODELS ====================

        print("\nEvaluating stacking combinations")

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

        summary = save_progress(
            fold_rows,
            weight_rows
        )

        print(
            f"\nOuter fold {fold} completed."
        )

        print("Progress saved.")

        display_results(summary)

    # ==================== ENHANCED COMPARISON ====================

    print("\n" + "=" * 100)

    print("FINAL ENHANCED STACKING COMPARISON")

    print("=" * 100)

    display_results(summary)

    # ==================== MERGE PREVIOUS RESULTS ====================

    previous["Source"] = "Previous experiments"

    summary["Source"] = "Enhanced experiments"

    combined = pd.concat(
        [previous, summary],
        ignore_index=True
    )

    combined = apply_selection_rule(
        combined
    )

    combined.to_csv(
        OUTPUT_DIR / "all_models_comparison.csv",
        index=False
    )

    print("\n" + "=" * 100)

    print("FINAL COMPARISON: ALL STACKING EXPERIMENTS")

    print("=" * 100)

    display_results(combined)

    # ==================== ACCEPTED MODELS ====================

    accepted = combined[
        combined["accepted"]
    ].copy()

    accepted.to_csv(
        OUTPUT_DIR / "accepted_models.csv",
        index=False
    )

    accepted_stacking = accepted[
        accepted["Type"] == "Stacking"
    ]

    print("\n" + "=" * 100)

    if not accepted_stacking.empty:

        best_stack = accepted_stacking.iloc[0]

        print("BEST ACCEPTED STACKING MODEL")

        print(
            "Model:", best_stack["Model"]
        )

        print(
            "Members:", best_stack["Members"]
        )

        print(
            f"CV AUC: "
            f"{best_stack['val_roc_auc']:.4%}"
        )

        print(
            f"Gap: "
            f"{best_stack['gap_pp']:.4f} pp"
        )

        print(
            f"CV F1: "
            f"{best_stack['val_f1']:.4%}"
        )

    else:

        print(
            "No stacking configuration "
            "satisfies the maximum gap."
        )

    if not accepted.empty:

        best = accepted.iloc[0]

        accepted.head(1).to_csv(
            OUTPUT_DIR / "best_configuration.csv",
            index=False
        )

        print("\nBEST ACCEPTED OVERALL MODEL")

        print("Model:", best["Model"])

        print(
            f"CV AUC: {best['val_roc_auc']:.4%}"
        )

        print(
            f"Gap: {best['gap_pp']:.4f} pp"
        )

    print("=" * 100)

    print(
        f"Total execution time: "
        f"{(time.perf_counter() - start) / 60:.2f} minutes"
    )

    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
