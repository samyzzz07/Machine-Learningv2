import time

from sklearn.model_selection import cross_validate

from ..nn_model import build_nn

from .utils.feature_importance import evaluate_feature_importance

from ..overfitting_analysis import (
    prepare_data,
    validate_features,
    SCORING
)


# ==================== CONFIGURATION ====================

HIDDEN_LAYERS = (128, 64, 32)

DROPOUT = 0.6

WEIGHT_DECAY = 0.01

EPOCHS = 12

LEARNING_RATE = 0.001

BATCH_SIZE = 512

DEVICE = "cuda"


# ==================== MAIN PIPELINE ====================

def main():

    start_time = time.perf_counter()

    print("=" * 90)
    print("NEURAL NETWORK - PERMUTATION FEATURE IMPORTANCE")
    print("=" * 90)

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

    print("\nNumber of features:", len(all_features))

    # ==================== MODEL CONFIGURATION ====================

    print("\nREGULARIZED NEURAL NETWORK CONFIGURATION")

    print("-" * 60)

    print("Hidden layers:", HIDDEN_LAYERS)
    print("Dropout:", DROPOUT)
    print("Weight decay:", WEIGHT_DECAY)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Batch size:", BATCH_SIZE)
    print("Class weight: Balanced")
    print("Device:", DEVICE)

    model = build_nn(
        selected_features=all_features,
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
        all_features
    )

    # ==================== CROSS-VALIDATION ====================

    print("\n" + "=" * 90)
    print("TRAINING NEURAL NETWORK ON CROSS-VALIDATION FOLDS")
    print("=" * 90)

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=splits,
        scoring=SCORING,
        return_train_score=True,
        return_estimator=True,
        n_jobs=1,
        error_score="raise",
        verbose=2
    )

    cv_results["validation_indices"] = [
        val_idx for _, val_idx in splits
    ]

    # ==================== VERIFY PERFORMANCE ====================

    train_auc = cv_results[
        "train_roc_auc"
    ].mean()

    val_auc = cv_results[
        "test_roc_auc"
    ].mean()

    gap = abs(train_auc - val_auc)

    print("\n" + "=" * 90)
    print("MODEL PERFORMANCE VERIFICATION")
    print("=" * 90)

    print(
        f"Training ROC-AUC: {train_auc:.4%}"
    )

    print(
        f"Validation ROC-AUC: {val_auc:.4%}"
    )

    print(
        f"Generalization gap: {gap * 100:.4f} pp"
    )

    print(
        f"Average training time: "
        f"{cv_results['fit_time'].mean():.4f} seconds"
    )

    if gap <= 0.015:

        print("Generalization constraint: PASSED")

    else:

        print("Generalization constraint: FAILED")

        print(
            "Warning: The retrained model exceeded "
            "the previously observed gap constraint."
        )

    # ==================== PERMUTATION IMPORTANCE ====================

    print("\n" + "=" * 90)
    print("CALCULATING PERMUTATION FEATURE IMPORTANCE")
    print("=" * 90)

    importance_df = evaluate_feature_importance(
        cv_results,
        X_train,
        y_train,
        model_name="Neural Network"
    )

    # ==================== EXECUTION SUMMARY ====================

    duration = time.perf_counter() - start_time

    print("\n" + "=" * 90)
    print("EXECUTION SUMMARY")
    print("=" * 90)

    print(
        f"Total execution time: {duration:.2f} seconds"
    )

    print(
        f"Total execution time: {duration / 60:.2f} minutes"
    )

    return importance_df


if __name__ == "__main__":

    main()