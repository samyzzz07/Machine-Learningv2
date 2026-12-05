import pandas as pd


from .preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from .data_split import split_data

from .models import (
    build_hgb,
    build_rf,
    build_lr,
    HGB_FEATURES,
    RF_FEATURES,
    LR_FEATURES
)

from .evaluate import evaluate_cv


def main():

    print("=" * 50)
    print("HOTEL CANCELLATION CLASSIFICATION")
    print("=" * 50)

    # Step 1: Dataset preparation
    df = MakeClassificationCSV(
        include_additional=True
    )

    # Step 2: Preserve the original grouping
    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    # Step 3: Data splitting
    (
        X_train, X_test,
        y_train, y_test,
        groups_train, groups_test
    ) = split_data(
        df,
        group_features=group_features
    )

    all_features = X_train.columns.tolist()

    # Step 4: Define experiments
    experiments = [
        (
            "HGB - Full",
            build_hgb(all_features),
            len(all_features)
        ),

        (
            "HGB - Selected",
            build_hgb(HGB_FEATURES),
            len(HGB_FEATURES)
        ),

        (
            "HGB - Selected Balanced",
            build_hgb(
                HGB_FEATURES,
                class_weight="balanced"
            ),
            len(HGB_FEATURES)
        ),

        (
            "RF - Full",
            build_rf(all_features),
            len(all_features)
        ),

        (
            "RF - Selected",
            build_rf(RF_FEATURES),
            len(RF_FEATURES)
        ),

        (
            "RF - Selected Balanced",
            build_rf(
                RF_FEATURES,
                class_weight="balanced"
            ),
            len(RF_FEATURES)
        ),

        (
            "LR - Full",
            build_lr(all_features),
            len(all_features)
        ),

        (
            "LR - Selected",
            build_lr(LR_FEATURES),
            len(LR_FEATURES)
        ),

        (
            "LR - Selected Balanced",
            build_lr(
                LR_FEATURES,
                class_weight="balanced"
            ),
            len(LR_FEATURES)
        )

    ]

    comparison = []

    # Step 5: Evaluate experiments
    for name, model, feature_count in experiments:

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        print("Number of features:", feature_count)

        results = evaluate_cv(
            model,
            X_train,
            y_train,
            groups_train
        )

        comparison.append({
            "Experiment": name,
            "Features": feature_count,
            "Accuracy": results["test_accuracy"].mean(),
            "Precision": results["test_precision"].mean(),
            "Recall": results["test_recall"].mean(),
            "F1": results["test_f1"].mean(),
            "ROC-AUC": results["test_roc_auc"].mean(),
            "Time": results["fit_time"].mean()
        })

    # Step 6: Final comparison
    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 80)
    print("FEATURE SELECTION AND BALANCING COMPARISON")
    print("=" * 80)

    print(comparison_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()