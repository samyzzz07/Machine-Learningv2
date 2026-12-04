from .preprocessing import MakeClassificationCSV
from .data_split import split_data
from .models import build_rf, RF_FEATURES
from .evaluate import evaluate_cv


def main():

    print("=" * 50)
    print("HOTEL CANCELLATION CLASSIFICATION")
    print("=" * 50)

    # Step 1: Dataset preparation
    df = MakeClassificationCSV()

    # Step 2: Data splitting
    (
        X_train, X_test,
        y_train, y_test,
        groups_train, groups_test
    ) = split_data(df)

    # Step 3: Random Forest with selected features
    print("\n" + "=" * 50)
    print("RANDOM FOREST BASELINE - 13 SELECTED FEATURES")
    print("=" * 50)

    print("\nNumber of features:", len(RF_FEATURES))
    print("Selected features:", RF_FEATURES)

    # rf = build_rf(RF_FEATURES)
    # Experiment 1: Original Random Forest
    rf_baseline = build_rf(RF_FEATURES)

    # Experiment 2: Balanced Random Forest
    rf_balanced = build_rf(
        RF_FEATURES,
        class_weight="balanced"
    )

    # Step 4: Cross-validation
    cv_results = evaluate_cv(
        rf,
        X_train,
        y_train,
        groups_train
    )


if __name__ == "__main__":
    main()