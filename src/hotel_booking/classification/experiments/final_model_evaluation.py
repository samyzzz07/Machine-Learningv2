
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
)

from ..preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from ..data_split import split_data

from ..models import (
    HGB_FEATURES,
    RF_FEATURES,
    NN_FEATURES
)

from ..overfitting_analysis import validate_features

from ..hgb_tuned import build_final_hgb
from ..rf_tuned import build_final_rf
from ..nn_final import build_final_nn

from ..nested_stacking_experiments import (
    ROOT,
    DEVICE,
    INNER_FOLDS,
    RANDOM_STATE,
    METRICS,
    create_inner_splits,
    build_meta_model,
    get_scores,
    get_predictions,
    compute_metrics,
)


# ==================== CONFIGURATION ====================

OUTPUT_DIR = ROOT / "outputs/results/final_model_evaluation"

MEMBERS = ("HGB", "RF", "NN")

HGB_NAME = "HGB Tuned"
STACK_NAME = "Exp 4 - HGB + RF + NN"

EXPECTED_TRAIN = 42440
EXPECTED_TEST = 10610

TIMING_REPEATS = 3


# ==================== DATA PREPARATION ====================

def prepare_final_data():

    df = MakeClassificationCSV(
        include_additional=True
    )

    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    if df.shape != (53050, 26) or len(group_features) != 22:

        raise ValueError(
            "Dataset differs from the nested experiment configuration."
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

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test

    ) = [
        obj.reset_index(drop=True)
        for obj in (
            X_train,
            X_test,
            y_train,
            y_test,
            groups_train,
            groups_test
        )
    ]

    if (
        X_train.shape != (EXPECTED_TRAIN, 25)
        or X_test.shape != (EXPECTED_TEST, 25)
    ):

        raise ValueError(
            "Train/test shapes differ from the original experiment."
        )

    overlap = set(groups_train) & set(groups_test)

    if overlap:

        raise ValueError(
            f"Group leakage: {len(overlap)} overlapping groups."
        )

    print(f"Training samples: {len(X_train):,}")
    print(f"Testing samples: {len(X_test):,}")
    print("Overlapping groups: 0")
    print(f"NN device: {DEVICE}")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test
    )


# ==================== BUILD FINALISTS ====================

def build_finalists():

    models = {
        "HGB": build_final_hgb(),

        "RF": build_final_rf(),

        "NN": build_final_nn(
            device=DEVICE,
            verbose=False
        )
    }

    features = {
        "HGB": HGB_FEATURES,
        "RF": RF_FEATURES,
        "NN": NN_FEATURES
    }

    for name, model in models.items():

        validate_features(
            model,
            features[name]
        )

    return models


# ==================== TIMING HELPERS ====================

def sync_device():

    if DEVICE == "cuda":

        torch.cuda.synchronize()


def timed_fit(model, X, y):

    sync_device()

    start = time.perf_counter()

    model.fit(X, y)

    sync_device()

    return time.perf_counter() - start


# ==================== TRAIN FINALISTS ====================

def train_finalists(
    X_train,
    y_train,
    groups_train
):

    templates = build_finalists()

    splits = create_inner_splits(
        X_train,
        y_train,
        groups_train
    )

    oof = np.full(
        (len(X_train), len(MEMBERS)),
        np.nan
    )

    fitted = {}
    timings = []

    for j, name in enumerate(MEMBERS):

        print(
            f"\nTraining {name}",
            flush=True
        )

        oof_fit_seconds = 0.0

        # Generate out-of-fold predictions.

        for fold, (train_idx, val_idx) in enumerate(
            splits,
            start=1
        ):

            print(
                f"    OOF fold {fold}/{INNER_FOLDS}",
                flush=True
            )

            model = clone(templates[name])

            oof_fit_seconds += timed_fit(
                model,
                X_train.iloc[train_idx],
                y_train.iloc[train_idx]
            )

            oof[val_idx, j] = get_scores(
                model,
                X_train.iloc[val_idx]
            )

            del model

        # Refit on the complete training set.

        print(
            "    Full training refit",
            flush=True
        )

        model = clone(templates[name])

        full_fit_seconds = timed_fit(
            model,
            X_train,
            y_train
        )

        fitted[name] = model

        timings.append({
            "model": name,
            "oof_fit_seconds": oof_fit_seconds,
            "full_fit_seconds": full_fit_seconds
        })

    if not np.isfinite(oof).all():

        raise ValueError(
            "Incomplete OOF predictions."
        )

    # Train the stacking meta-model.

    print(
        "\nTraining stacking meta-model on OOF scores",
        flush=True
    )

    meta = build_meta_model()

    meta_fit_seconds = timed_fit(
        meta,
        oof,
        y_train
    )

    timings.append({
        "model": "Meta-model",
        "oof_fit_seconds": 0.0,
        "full_fit_seconds": meta_fit_seconds
    })

    # Independent training cost for each finalist.

    hgb_fit_seconds = timings[0]["full_fit_seconds"]

    stack_fit_seconds = sum(
        row["oof_fit_seconds"]
        + row["full_fit_seconds"]
        for row in timings
    )

    pd.DataFrame(timings).to_csv(
        OUTPUT_DIR / "fit_times.csv",
        index=False
    )

    # Extract learned meta-model coefficients.

    scaler = meta.named_steps["scaler"]

    classifier = meta.named_steps["classifier"]

    coefficients = classifier.coef_[0]

    raw_coefficients = (
        coefficients / scaler.scale_
    )

    pd.DataFrame({
        "base_model": MEMBERS,

        "standardized_coefficient": coefficients,

        "raw_score_coefficient": raw_coefficients

    }).to_csv(
        OUTPUT_DIR / "meta_model_coefficients.csv",
        index=False
    )

    # Save the meta-model intercept.

    (OUTPUT_DIR / "meta_model_intercept.json").write_text(

        json.dumps({

            "standardized_intercept": float(
                classifier.intercept_[0]
            ),

            "raw_score_intercept": float(
                classifier.intercept_[0]
                - np.dot(
                    raw_coefficients,
                    scaler.mean_
                )
            )

        }, indent=2),

        encoding="utf-8"
    )

    return (
        fitted,
        meta,
        hgb_fit_seconds,
        stack_fit_seconds
    )


# ==================== STACKING PREDICTION ====================

def predict_stack(fitted, meta, X):

    meta_X = np.column_stack([
        get_scores(fitted[name], X)
        for name in MEMBERS
    ])

    return get_scores(
        meta,
        meta_X
    )


# ==================== INFERENCE TIME ====================

def timed_predict(predict, X):

    # Warm up before measuring inference time.

    predict(
        X.iloc[:min(128, len(X))]
    )

    sync_device()

    times = []

    scores = None

    for _ in range(TIMING_REPEATS):

        sync_device()

        start = time.perf_counter()

        scores = predict(X)

        sync_device()

        times.append(
            time.perf_counter() - start
        )

    return (
        scores,
        float(np.median(times))
    )


# ==================== VISUALIZATIONS ====================

def save_plots(
    y_test,
    scores,
    predictions,
    comparison
):

    # ==================== ROC CURVES ====================

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for name, values in scores.items():

        fpr, tpr, _ = roc_curve(
            y_test,
            values
        )

        auc = comparison.loc[
            comparison["Model"] == name,
            "test_roc_auc"
        ].iloc[0]

        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC={auc:.4f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Random"
    )

    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Held-out test ROC curves"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "roc_curves.png",
        dpi=300
    )

    plt.close(fig)

    # ==================== PR CURVES ====================

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for name, values in scores.items():

        precision, recall, _ = precision_recall_curve(
            y_test,
            values
        )

        ap = comparison.loc[
            comparison["Model"] == name,
            "test_pr_auc"
        ].iloc[0]

        ax.plot(
            recall,
            precision,
            label=f"{name} (AP={ap:.4f})"
        )

    ax.axhline(
        float(y_test.mean()),
        linestyle="--",
        color="gray",
        label="Prevalence"
    )

    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Held-out test precision-recall curves"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "pr_curves.png",
        dpi=300
    )

    plt.close(fig)

    # ==================== CONFUSION MATRICES ====================

    for name, filename in (
        (HGB_NAME, "hgb"),
        (STACK_NAME, "stacking")
    ):

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions[name],

            labels=[0, 1],

            display_labels=[
                "Not canceled",
                "Canceled"
            ],

            cmap="Blues",
            colorbar=False,
            ax=ax
        )

        ax.set_title(name)

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"confusion_matrix_{filename}.png",
            dpi=300
        )

        plt.close(fig)

    # ==================== METRICS COMPARISON ====================

    metric_cols = [
        f"test_{metric}"
        for metric in METRICS
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    plot_df = (
        comparison
        .set_index("Model")[metric_cols]
        .T * 100
    )

    plot_df.index = [
        metric.upper()
        for metric in METRICS
    ]

    plot_df.plot.bar(
        ax=ax,
        rot=0
    )

    ax.set(
        ylabel="Score (%)",
        title="Finalists: held-out test performance",
        ylim=(0, 105)
    )

    for bars in ax.containers:

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=8
        )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "metrics_comparison.png",
        dpi=300
    )

    plt.close(fig)


# ==================== MAIN PIPELINE ====================

def main():

    start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.random.seed(RANDOM_STATE)

    torch.manual_seed(RANDOM_STATE)

    print("=" * 90)

    print(
        "FINAL MODEL EVALUATION: HGB VS HGB + RF + NN"
    )

    print("=" * 90)

    # ==================== PREPARE DATA ====================

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test

    ) = prepare_final_data()

    # ==================== TRAIN MODELS ====================

    (
        fitted,
        meta,
        hgb_fit,
        stack_fit

    ) = train_finalists(
        X_train,
        y_train,
        groups_train
    )

    # Both finalists are trained before test evaluation.

    predictors = {

        HGB_NAME: lambda X: get_scores(
            fitted["HGB"],
            X
        ),

        STACK_NAME: lambda X: predict_stack(
            fitted,
            meta,
            X
        )
    }

    fit_times = {
        HGB_NAME: hgb_fit,
        STACK_NAME: stack_fit
    }

    scores = {}
    predictions = {}
    rows = []

    # ==================== EVALUATE MODELS ====================

    for name, predict in predictors.items():

        print(
            f"\nEvaluating {name}",
            flush=True
        )

        train_scores = predict(
            X_train
        )

        test_scores, inference_seconds = timed_predict(
            predict,
            X_test
        )

        # Both models use a fixed threshold of 0.5.

        train_pred = get_predictions(
            "HGB",
            train_scores
        )

        test_pred = get_predictions(
            "HGB",
            test_scores
        )

        train_metrics = compute_metrics(
            y_train,
            train_scores,
            train_pred
        )

        test_metrics = compute_metrics(
            y_test,
            test_scores,
            test_pred
        )

        scores[name] = test_scores

        predictions[name] = test_pred

        rows.append({

            "Model": name,

            **{
                f"train_{key}": train_metrics[key]
                for key in METRICS
            },

            **{
                f"test_{key}": test_metrics[key]
                for key in METRICS
            },

            **{
                key: test_metrics[key]
                for key in ("TN", "FP", "FN", "TP")
            },

            "gap_pp": 100 * abs(
                train_metrics["roc_auc"]
                - test_metrics["roc_auc"]
            ),

            "training_time_seconds": fit_times[name],

            "inference_time_seconds": inference_seconds,

            "inference_ms_per_sample": (
                inference_seconds * 1000 / len(X_test)
            )
        })

    # ==================== SAVE COMPARISON ====================

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR / "final_model_comparison.csv",
        index=False
    )

    # ==================== SAVE TEST PREDICTIONS ====================

    pd.DataFrame({

        "test_row_position": np.arange(
            len(y_test)
        ),

        "actual": y_test.to_numpy(),

        "hgb_score": scores[HGB_NAME],

        "hgb_prediction": predictions[HGB_NAME],

        "stacking_score": scores[STACK_NAME],

        "stacking_prediction": predictions[STACK_NAME]

    }).to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # ==================== GENERATE GRAPHS ====================

    save_plots(
        y_test,
        scores,
        predictions,
        comparison
    )

    # ==================== PRINT FINAL RESULTS ====================

    print("\n" + "=" * 90)

    print(
        "FINAL TEST COMPARISON (threshold = 0.5)"
    )

    print("=" * 90)

    columns = (

        ["Model"]

        + [
            f"test_{metric}"
            for metric in METRICS
        ]

        + [
            "gap_pp",
            "training_time_seconds",
            "inference_time_seconds"
        ]
    )

    print(
        comparison[columns]
        .round(6)
        .to_string(index=False)
    )

    # ==================== PRINT CONFUSION MATRICES ====================

    print("\nTEST CONFUSION MATRICES")

    print(
        comparison[
            ["Model", "TN", "FP", "FN", "TP"]
        ].to_string(index=False)
    )

    # ==================== PRINT STACKING IMPROVEMENT ====================

    print(
        "\nSTACKING MINUS HGB (percentage points)"
    )

    for metric in METRICS:

        col = f"test_{metric}"

        delta = 100 * (
            comparison.loc[1, col]
            - comparison.loc[0, col]
        )

        print(
            f"{metric}: {delta:+.4f} pp"
        )

    # ==================== EXECUTION SUMMARY ====================

    duration = (
        time.perf_counter() - start
    )

    print(
        f"\nTotal execution time: "
        f"{duration / 60:.2f} minutes"
    )

    print(
        "Results saved to:",
        OUTPUT_DIR
    )

    return comparison


if __name__ == "__main__":

    main()
