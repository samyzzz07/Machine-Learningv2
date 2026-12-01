from .preprocessing import MakeClassificationCSV
from .data_split import split_data
from .models import build_hgb, HGB_FEATURES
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

    # Step 3: HGB with selected features
    print("\n" + "=" * 50)
    print("HGB BASELINE - 13 SELECTED FEATURES")
    print("=" * 50)

    print("\nNumber of features:", len(HGB_FEATURES))
    print("Selected features:", HGB_FEATURES)

    hgb = build_hgb(HGB_FEATURES)

    # Step 4: Cross-validation
    cv_results = evaluate_cv(
        hgb,
        X_train,
        y_train,
        groups_train
    )

    # Step 5: Check overlapping selected feature combinations
    overlap = X_train[HGB_FEATURES].drop_duplicates().merge(
        X_test[HGB_FEATURES].drop_duplicates(),
        on=HGB_FEATURES
    )

    print("\nOverlapping selected feature combinations:",
          len(overlap))


if __name__ == "__main__":
    main()