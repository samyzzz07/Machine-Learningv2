
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
import sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import (
    RocCurveDisplay,
    PrecisionRecallDisplay,
    ConfusionMatrixDisplay,
)

from .preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES,
)

from .data_split import split_data

from .nested_stacking_experiments import (
    ROOT,
    DEVICE,
    RANDOM_STATE,
    INNER_FOLDS,
    METRICS,
    create_inner_splits,
    build_meta_model,
    get_scores,
    compute_metrics,
)

from .enhanced_stacking_experiments import (
    build_enhanced_models,
)

from .pca_lda_experiments import (
    fit_pipeline_with_groups,
)


# ==================== CONFIGURATION ====================

OUTPUT_DIR = (
    ROOT / "outputs/results/final_model_evaluation_exp10"
)

MODEL_DIR = (
    ROOT / "outputs/models/classification"
)

MODEL_PATH = MODEL_DIR / "final_stacking_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

MEMBERS = (
    "HGB",
    "RF_LDA",
    "NN_PCA_LDA",
    "SVM",
    "LR_LDA",
)

MODEL_NAME = "Exp 10 - Enhanced All Five"

HGB_NAME = "HGB Tuned"

MAX_GAP_PP = 2.0

THRESHOLD = 0.5

CV_REFERENCE = {
    HGB_NAME: {
        "auc": 0.880325,
        "gap_pp": 1.4327,
    },
    MODEL_NAME: {
        "auc": 0.881690,
        "gap_pp": 1.5599,
    },
}


# ==================== DATA PREPARATION ====================

def prepare_data():

    df = MakeClassificationCSV(
        include_additional=True
    )

    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    if df.shape != (53050, 26):
        raise ValueError("Unexpected dataset shape.")

    if len(group_features) != 22:
        raise ValueError("Unexpected grouping features.")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test,
    ) = split_data(
        df,
        group_features=group_features,
    )

    if set(groups_train) & set(groups_test):
        raise ValueError("Train/test group leakage.")

    if X_train.shape != (42440, 25):
        raise ValueError("Unexpected training shape.")

    if X_test.shape != (10610, 25):
        raise ValueError("Unexpected testing shape.")

    return tuple(
        obj.reset_index(drop=True)
        for obj in (
            X_train,
            X_test,
            y_train,
            y_test,
            groups_train,
            groups_test,
        )
    )


# ==================== TIMING ====================

def sync_device():

    if DEVICE == "cuda":
        torch.cuda.synchronize()


def timed_fit(model, X, y, groups=None):

    sync_device()

    start = time.perf_counter()

    if groups is None:

        model.fit(X, y)

    else:

        fit_pipeline_with_groups(
            model,
            X,
            y,
            groups,
        )

    sync_device()

    return time.perf_counter() - start


def timed_predict(predict, X):

    sync_device()

    start = time.perf_counter()

    scores = predict(X)

    sync_device()

    return scores, time.perf_counter() - start


# ==================== FINAL TRAINING ====================

def train_final_model(
    X_train,
    y_train,
    groups_train,
):

    templates = build_enhanced_models()

    splits = create_inner_splits(
        X_train,
        y_train,
        groups_train,
    )

    oof = np.full(
        (len(X_train), len(MEMBERS)),
        np.nan,
    )

    fitted_models = {}

    timings = []

    for j, name in enumerate(MEMBERS):

        print("\nTraining:", name, flush=True)

        oof_fit_time = 0.0

        # Generate OOF predictions.

        for fold, (tr_idx, va_idx) in enumerate(
            splits,
            start=1,
        ):

            print(
                f"    OOF fold {fold}/{INNER_FOLDS}",
                flush=True,
            )

            model = clone(templates[name])

            oof_fit_time += timed_fit(
                model,
                X_train.iloc[tr_idx],
                y_train.iloc[tr_idx],
                groups_train.iloc[tr_idx],
            )

            oof[va_idx, j] = get_scores(
                model,
                X_train.iloc[va_idx],
            )

            del model

        # Fit on the complete training dataset.

        print(
            "    Full training refit",
            flush=True,
        )

        model = clone(templates[name])

        full_fit_time = timed_fit(
            model,
            X_train,
            y_train,
            groups_train,
        )

        fitted_models[name] = model

        timings.append({
            "model": name,
            "oof_fit_seconds": oof_fit_time,
            "full_fit_seconds": full_fit_time,
        })

    if not np.isfinite(oof).all():

        raise ValueError(
            "Incomplete or invalid OOF predictions."
        )

    # Train the Logistic Regression meta-model.

    print(
        "\nTraining Logistic Regression meta-model",
        flush=True,
    )

    meta_model = build_meta_model()

    meta_time = timed_fit(
        meta_model,
        oof,
        y_train,
    )

    timings.append({
        "model": "Meta-model",
        "oof_fit_seconds": 0.0,
        "full_fit_seconds": meta_time,
    })

    timings_df = pd.DataFrame(timings)

    timings_df.to_csv(
        OUTPUT_DIR / "fit_times.csv",
        index=False,
    )

    hgb_fit_time = float(
        timings_df.loc[
            timings_df["model"] == "HGB",
            "full_fit_seconds",
        ].iloc[0]
    )

    stacking_fit_time = float(
        (
            timings_df["oof_fit_seconds"]
            + timings_df["full_fit_seconds"]
        ).sum()
    )

    return (
        fitted_models,
        meta_model,
        hgb_fit_time,
        stacking_fit_time,
    )


# ==================== STACKING PREDICTION ====================

def predict_stack(
    fitted_models,
    meta_model,
    X,
    members=MEMBERS,
):

    meta_X = np.column_stack([
        get_scores(fitted_models[name], X)
        for name in members
    ])

    return get_scores(
        meta_model,
        meta_X,
    )


# ==================== FINAL EVALUATION ====================

def evaluate_final_model(
    fitted_models,
    meta_model,
    X_train,
    X_test,
    y_train,
    y_test,
    hgb_fit_time,
    stacking_fit_time,
):

    predictors = {
        HGB_NAME: lambda X: get_scores(
            fitted_models["HGB"], X
        ),

        MODEL_NAME: lambda X: predict_stack(
            fitted_models,
            meta_model,
            X,
        ),
    }

    fit_times = {
        HGB_NAME: hgb_fit_time,
        MODEL_NAME: stacking_fit_time,
    }

    rows = []

    scores = {}

    predictions = {}

    for name, predict in predictors.items():

        print("\nEvaluating:", name, flush=True)

        train_scores = predict(X_train)

        test_scores, inference_time = timed_predict(
            predict,
            X_test,
        )

        train_pred = (
            train_scores >= THRESHOLD
        ).astype(int)

        test_pred = (
            test_scores >= THRESHOLD
        ).astype(int)

        train_metrics = compute_metrics(
            y_train,
            train_scores,
            train_pred,
        )

        test_metrics = compute_metrics(
            y_test,
            test_scores,
            test_pred,
        )

        scores[name] = test_scores

        predictions[name] = test_pred

        row = {
            "Model": name,

            "cv_roc_auc": CV_REFERENCE[name]["auc"],

            "cv_gap_pp": CV_REFERENCE[name]["gap_pp"],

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

            "train_test_gap_pp": 100 * abs(
                train_metrics["roc_auc"]
                - test_metrics["roc_auc"]
            ),

            "training_time_seconds": fit_times[name],

            "inference_time_seconds": inference_time,

            "inference_ms_per_sample": (
                inference_time * 1000 / len(X_test)
            ),
        }

        rows.append(row)

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR / "final_model_comparison.csv",
        index=False,
    )

    pd.DataFrame({
        "actual": y_test.to_numpy(),

        "hgb_score": scores[HGB_NAME],

        "hgb_prediction": predictions[HGB_NAME],

        "stacking_score": scores[MODEL_NAME],

        "stacking_prediction": predictions[MODEL_NAME],

    }).to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    # ROC curves.

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, values in scores.items():

        RocCurveDisplay.from_predictions(
            y_test,
            values,
            name=name,
            ax=ax,
        )

    ax.plot([0, 1], [0, 1], "--", color="gray")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "roc_curves.png",
        dpi=300,
    )

    plt.close(fig)

    # Precision-recall curves.

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, values in scores.items():

        PrecisionRecallDisplay.from_predictions(
            y_test,
            values,
            name=name,
            ax=ax,
        )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "pr_curves.png",
        dpi=300,
    )

    plt.close(fig)

    # Confusion matrices.

    for name, filename in [
        (HGB_NAME, "hgb"),
        (MODEL_NAME, "stacking"),
    ]:

        fig, ax = plt.subplots(figsize=(6, 5))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions[name],
            labels=[0, 1],
            display_labels=[
                "Not canceled",
                "Canceled",
            ],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )

        ax.set_title(name)

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / f"confusion_matrix_{filename}.png",
            dpi=300,
        )

        plt.close(fig)

    return comparison


# ==================== SAVE FINAL MODEL ====================

def save_final_model(
    fitted_models,
    meta_model,
    X_train,
    X_test,
    comparison,
):

    bundle = {
        "model_name": MODEL_NAME,

        "base_models": fitted_models,

        "meta_model": meta_model,

        "members": list(MEMBERS),

        "features": X_train.columns.tolist(),

        "threshold": THRESHOLD,

        "positive_class": 1,

        "random_state": RANDOM_STATE,

        "device": DEVICE,
    }

    # Save the exact models used in evaluation.

    temporary_path = MODEL_PATH.with_suffix(".tmp")

    joblib.dump(
        bundle,
        temporary_path,
        compress=3,
    )

    # Verify serialization.

    loaded = joblib.load(temporary_path)

    sample = X_test.iloc[:10]

    original = predict_stack(
        fitted_models,
        meta_model,
        sample,
    )

    restored = predict_stack(
        loaded["base_models"],
        loaded["meta_model"],
        sample,
        loaded["members"],
    )

    np.testing.assert_allclose(
        original,
        restored,
        rtol=1e-5,
        atol=1e-6,
    )

    temporary_path.replace(MODEL_PATH)

    print("\nModel serialization verified.")

    # Extract the actual learned coefficients.

    scaler = meta_model.named_steps["scaler"]

    classifier = meta_model.named_steps["classifier"]

    coefficients = classifier.coef_[0]

    raw_coefficients = coefficients / scaler.scale_

    weights = pd.DataFrame({
        "base_model": MEMBERS,

        "standardized_coefficient": coefficients,

        "raw_score_coefficient": raw_coefficients,
    })

    weights.to_csv(
        OUTPUT_DIR / "meta_model_coefficients.csv",
        index=False,
    )

    test_row = comparison.loc[
        comparison["Model"] == MODEL_NAME
    ].iloc[0]

    metadata = {
        "model_name": MODEL_NAME,

        "base_models": list(MEMBERS),

        "meta_model": "Logistic Regression",

        "meta_scaler": "StandardScaler",

        "number_of_features": len(X_train.columns),

        "features": X_train.columns.tolist(),

        "training_samples": len(X_train),

        "reserved_test_samples": len(X_test),

        "threshold": THRESHOLD,

        "random_state": RANDOM_STATE,

        "device": DEVICE,

        "maximum_cv_gap_pp": MAX_GAP_PP,

        "validation_roc_auc": (
            CV_REFERENCE[MODEL_NAME]["auc"]
        ),

        "validation_gap_pp": (
            CV_REFERENCE[MODEL_NAME]["gap_pp"]
        ),

        "test_metrics": {
            metric: float(test_row[f"test_{metric}"])
            for metric in METRICS
        },

        "standardized_coefficients": {
            name: float(value)
            for name, value in zip(
                MEMBERS,
                coefficients,
            )
        },

        "raw_score_coefficients": {
            name: float(value)
            for name, value in zip(
                MEMBERS,
                raw_coefficients,
            )
        },

        "standardized_intercept": float(
            classifier.intercept_[0]
        ),

        "raw_score_intercept": float(
            classifier.intercept_[0]
            - np.dot(
                raw_coefficients,
                scaler.mean_,
            )
        ),

        "sklearn_version": sklearn.__version__,

        "torch_version": str(torch.__version__),

        "probability_calibrated": False,
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\nFINAL META-MODEL WEIGHTS")

    print(weights.round(6).to_string(index=False))

    print("\nFinal model saved to:", MODEL_PATH)


# ==================== MAIN PIPELINE ====================

def main():

    start = time.perf_counter()

    sklearn.set_config(
        enable_metadata_routing=True
    )

    np.random.seed(RANDOM_STATE)

    torch.manual_seed(RANDOM_STATE)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 90)

    print("FINAL HOTEL CANCELLATION CLASSIFICATION")

    print("=" * 90)

    print("Selected model:", MODEL_NAME)

    print("Members:", " + ".join(MEMBERS))

    print("Maximum CV gap:", MAX_GAP_PP, "pp")

    print("NN device:", DEVICE)

    # Stage 1: Prepare data.

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test,
    ) = prepare_data()

    # Stage 2: Train final stacking model.

    (
        fitted_models,
        meta_model,
        hgb_fit_time,
        stacking_fit_time,
    ) = train_final_model(
        X_train,
        y_train,
        groups_train,
    )

    # Stage 3: Evaluate final model.

    comparison = evaluate_final_model(
        fitted_models,
        meta_model,
        X_train,
        X_test,
        y_train,
        y_test,
        hgb_fit_time,
        stacking_fit_time,
    )

    # Stage 4: Save the evaluated model.

    save_final_model(
        fitted_models,
        meta_model,
        X_train,
        X_test,
        comparison,
    )

    # Stage 5: Display results.

    print("\n" + "=" * 100)

    print("FINAL TEST COMPARISON")

    print("=" * 100)

    columns = [
        "Model",
        "cv_roc_auc",
        "cv_gap_pp",
        "test_roc_auc",
        "test_pr_auc",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "train_test_gap_pp",
    ]

    print(
        comparison[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nCONFUSION MATRICES")

    print(
        comparison[
            ["Model", "TN", "FP", "FN", "TP"]
        ].to_string(index=False)
    )

    print("\nTRAINING AND INFERENCE TIMES")

    print(
        comparison[[
            "Model",
            "training_time_seconds",
            "inference_time_seconds",
            "inference_ms_per_sample",
        ]].round(6).to_string(index=False)
    )

    print(
        f"\nTotal execution time: "
        f"{(time.perf_counter() - start) / 60:.2f} minutes"
    )

    print("\nResults saved to:", OUTPUT_DIR)

    print("Model saved to:", MODEL_PATH)

    return comparison


if __name__ == "__main__":

    main()
