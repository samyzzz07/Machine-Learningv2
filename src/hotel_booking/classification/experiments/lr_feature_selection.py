from ..preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from ..data_split import split_data
from ..models import build_lr
from .utils.feature_selection import run_feature_experiments


# ==================== LR EXPERIMENTS ====================

LR_EXPERIMENTS = {

    "Experiment 4": [
        "ADR",
        "has_agent",
        "total_guests",
        "Babies",
        "Children",
        "StaysInWeekendNights",
        "PreviousCancellations",
        "Adults",
        "has_children",
        "Meal",
        "ReservedRoomType"
    ],

    "Experiment 5": [
        "ADR",
        "has_agent",
        "total_guests",
        "Babies",
        "Children",
        "StaysInWeekendNights",
        "PreviousCancellations",
        "Adults",
        "has_children",
        "Meal",
        "ReservedRoomType",
        "total_nights",
        "MarketSegment",
        "StaysInWeekNights",
        "IsRepeatedGuest"
    ]
}


# ==================== BALANCED LR BUILDER ====================

def build_balanced_lr(selected_features):

    return build_lr(
        selected_features=selected_features,
        C=1.0,
        class_weight="balanced"
    )


# ==================== MAIN PIPELINE ====================

def main():

    print("=" * 60)
    print("LOGISTIC REGRESSION - FEATURE SELECTION")
    print("=" * 60)

    # Step 1: Prepare dataset
    df = MakeClassificationCSV(
        include_additional=True
    )

    # Step 2: Preserve original grouping
    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    # Step 3: Split dataset
    (
        X_train, X_test,
        y_train, y_test,
        groups_train, groups_test
    ) = split_data(
        df,
        group_features=group_features
    )

    # Step 4: Display selected features
    for name, dropped_features in LR_EXPERIMENTS.items():

        selected_features = [
            col for col in X_train.columns
            if col not in dropped_features
        ]

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        print("Selected features:")

        for feature in selected_features:
            print("-", feature)

        print(
            "Number of features:",
            len(selected_features)
        )

    # Step 5: Run feature selection experiments
    comparison_df = run_feature_experiments(
        X_train,
        y_train,
        groups_train,
        model_builder=build_balanced_lr,
        model_name="Balanced Logistic Regression",
        experiments=LR_EXPERIMENTS
    )

    return comparison_df


if __name__ == "__main__":
    main()