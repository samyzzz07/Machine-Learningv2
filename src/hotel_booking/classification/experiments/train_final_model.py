
import json
import time
import joblib
import numpy as np
import torch

from sklearn.base import clone

from .final_model_evaluation import (
    prepare_final_data,
    build_finalists,
    predict_stack,
    timed_fit,
    MEMBERS
)

from ..nested_stacking_experiments import (
    ROOT,
    DEVICE,
    RANDOM_STATE,
    INNER_FOLDS,
    create_inner_splits,
    build_meta_model,
    get_scores
)


# ==================== CONFIGURATION ====================

MODEL_DIR = ROOT / "artifacts/classification_exp4"

MODEL_PATH = MODEL_DIR / "final_stacking_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

THRESHOLD = 0.5


# ==================== TRAIN FINAL MODEL ====================

def main():

    start = time.perf_counter()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.random.seed(RANDOM_STATE)

    torch.manual_seed(RANDOM_STATE)

    print("=" * 80)

    print("TRAINING FINAL STACKING MODEL")

    print("=" * 80)

    print("Base models:", " + ".join(MEMBERS))

    print("Meta-model: Logistic Regression")

    print("NN device:", DEVICE)

    # ==================== PREPARE DATA ====================

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test

    ) = prepare_final_data()

    # Test data is not used for fitting.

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

    fitted_models = {}

    # ==================== TRAIN BASE MODELS ====================

    for j, name in enumerate(MEMBERS):

        print(
            f"\nTraining {name}",
            flush=True
        )

        for fold, (train_idx, val_idx) in enumerate(
            splits,
            start=1
        ):

            print(
                f"    OOF fold {fold}/{INNER_FOLDS}",
                flush=True
            )

            model = clone(
                templates[name]
            )

            timed_fit(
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

        model = clone(
            templates[name]
        )

        timed_fit(
            model,
            X_train,
            y_train
        )

        fitted_models[name] = model

    if not np.isfinite(oof).all():

        raise ValueError(
            "Incomplete OOF predictions."
        )

    # ==================== TRAIN META-MODEL ====================

    print(
        "\nTraining Logistic Regression meta-model"
    )

    meta_model = build_meta_model()

    meta_model.fit(
        oof,
        y_train
    )

    # ==================== PACKAGE MODELS ====================

    model_bundle = {

        "model_name": "HGB + RF + NN Stacking",

        "base_models": fitted_models,

        "meta_model": meta_model,

        "members": list(MEMBERS),

        "features": X_train.columns.tolist(),

        "threshold": THRESHOLD,

        "positive_class": 1,

        "random_state": RANDOM_STATE,

        "device": DEVICE
    }

    # ==================== SAVE MODEL ====================

    temporary_path = MODEL_PATH.with_suffix(".tmp")

    joblib.dump(
        model_bundle,
        temporary_path,
        compress=3
    )

    print("\nModel serialized successfully.")

    # ==================== VERIFY SAVED MODEL ====================

    loaded_bundle = joblib.load(
        temporary_path
    )

    sample = X_train.iloc[:10]

    original_scores = predict_stack(
        fitted_models,
        meta_model,
        sample
    )

    loaded_scores = predict_stack(
        loaded_bundle["base_models"],
        loaded_bundle["meta_model"],
        sample
    )

    np.testing.assert_allclose(
        original_scores,
        loaded_scores,
        rtol=1e-5,
        atol=1e-6
    )

    temporary_path.replace(
        MODEL_PATH
    )

    print("Model loading verification: PASSED")

    # ==================== SAVE METADATA ====================

    scaler = meta_model.named_steps["scaler"]

    classifier = meta_model.named_steps["classifier"]

    coefficients = classifier.coef_[0]

    metadata = {

        "model_name": model_bundle["model_name"],

        "base_models": list(MEMBERS),

        "meta_model": "Logistic Regression",

        "meta_scaler": "StandardScaler",

        "number_of_features": len(
            X_train.columns
        ),

        "features": X_train.columns.tolist(),

        "training_samples": len(X_train),

        "reserved_test_samples": len(X_test),

        "threshold": THRESHOLD,

        "device": DEVICE,

        "random_state": RANDOM_STATE,

        "standardized_coefficients": {

            name: float(coef)

            for name, coef in zip(
                MEMBERS,
                coefficients
            )
        },

        "raw_score_coefficients": {

            name: float(coef)

            for name, coef in zip(
                MEMBERS,
                coefficients / scaler.scale_
            )
        }
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # ==================== EXECUTION SUMMARY ====================

    duration = time.perf_counter() - start

    print("\n" + "=" * 80)

    print("FINAL MODEL SAVED SUCCESSFULLY")

    print("=" * 80)

    print("Model:", MODEL_PATH)

    print("Metadata:", METADATA_PATH)

    print(
        f"Model size: "
        f"{MODEL_PATH.stat().st_size / (1024 ** 2):.2f} MB"
    )

    print(
        f"Execution time: {duration:.2f} seconds"
    )


if __name__ == "__main__":

    main()
