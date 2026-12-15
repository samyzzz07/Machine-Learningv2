import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)

from ..preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from ..data_split import split_data
from ..models import build_svm


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / "outputs/results/svm_feature_selection"

N_SPLITS = 3
RANDOM_STATE = 42


# ==================== FEATURES TO REMOVE ====================

EXPERIMENT_2_DROPPED = [
    "is_prev_canceller",
    "Babies",
    "has_children",
    "Adults",
    "IsRepeatedGuest",
    "has_agent",
    "DistributionChannel"
]

EXPERIMENT_3_DROPPED = EXPERIMENT_2_DROPPED + [
    "StaysInWeekendNights",
    "Children",
    "total_guests",
    "ReservedRoomType",
    "Meal"
]


# ==================== EXPERIMENTS ====================

SVM_EXPERIMENTS = {

    "Experiment 2": EXPERIMENT_2_DROPPED,

    "Experiment 3": EXPERIMENT_3_DROPPED

}


# ==================== BASELINE RESULTS ====================

# Previously executed balanced SVM baseline

BASELINE_RESULTS = {

    "Experiment": "Experiment 1",

    "Features": 25,

    "Accuracy": 0.7668,

    "Precision": 0.5817,

    "Recall": 0.7997,

    "F1": 0.6735,

    "ROC-AUC": 0.8535,

    "Time": 70.8425

}


# ==================== MAIN PIPELINE ====================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 80)
    print("SVM - FEATURE SELECTION EXPERIMENTS")
    print("=" * 80)

    # ==================== DATA PREPARATION ====================

    df = MakeClassificationCSV(
        include_additional=True
    )

    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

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

    all_features = X_train.columns.tolist()

    if len(all_features) != 25:

        raise ValueError(
            "Expected 25 original features."
        )

    # ==================== CROSS-VALIDATION ====================

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(
        cv.split(
            X_train,
            y_train,
            groups_train
        )
    )

    scoring = {

        "accuracy": "accuracy",

        "precision": "precision",

        "recall": "recall",

        "f1": "f1",

        "roc_auc": "roc_auc"

    }

    # Reuse previously executed baseline

    comparison = [
        BASELINE_RESULTS.copy()
    ]

    print("\nReusing completed 25-feature baseline.")

    # ==================== FEATURE SELECTION ====================

    for name, dropped_features in SVM_EXPERIMENTS.items():

        print("\n" + "=" * 80)
        print(name)
        print("=" * 80)

        unknown_features = (
            set(dropped_features) - set(all_features)
        )

        if unknown_features:

            raise ValueError(
                f"Unknown features: {unknown_features}"
            )

        selected_features = [
            col for col in all_features
            if col not in dropped_features
        ]

        print("Number of features:", len(selected_features))

        print("\nDropped features:")

        for feature in dropped_features:

            print("-", feature)

        print("\nSelected features:")

        for feature in selected_features:

            print("-", feature)

        # ==================== BUILD MODEL ====================

        model = build_svm(
            selected_features=selected_features,
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        )

        # Verify that the preprocessor uses all selected features

        used_features = [
            col
            for _, _, columns
            in model.named_steps["preprocessor"].transformers
            for col in columns
        ]

        if (
            set(used_features) != set(selected_features)
            or len(used_features) != len(selected_features)
        ):

            raise ValueError(
                "Selected features do not match transformer features."
            )

        # ==================== EVALUATION ====================

        print("\nRunning cross-validation...", flush=True)

        results = cross_validate(
            model,
            X_train,
            y_train,
            cv=splits,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            return_estimator=False,
            error_score="raise",
            verbose=3
        )

        print("\nCross-validation results:")
        print("-" * 60)

        for metric in scoring:

            scores = results[f"test_{metric}"]

            print(
                f"{metric}: "
                f"{scores.mean():.4f} "
                f"(+/- {scores.std():.4f})"
            )

        print(
            f"\nAverage training time: "
            f"{results['fit_time'].mean():.2f} seconds"
        )

        comparison.append({

            "Experiment": name,

            "Features": len(selected_features),

            "Accuracy": results["test_accuracy"].mean(),

            "Precision": results["test_precision"].mean(),

            "Recall": results["test_recall"].mean(),

            "F1": results["test_f1"].mean(),

            "ROC-AUC": results["test_roc_auc"].mean(),

            "Time": results["fit_time"].mean()

        })

        # Save results after every completed experiment

        pd.DataFrame(comparison).to_csv(
            OUTPUT_DIR / "svm_feature_selection_comparison.csv",
            index=False
        )

    # ==================== FINAL COMPARISON ====================

    comparison_df = pd.DataFrame(comparison)

    comparison_df["AUC Change (pp)"] = (
        comparison_df["ROC-AUC"]
        - BASELINE_RESULTS["ROC-AUC"]
    ) * 100

    comparison_df["F1 Change (pp)"] = (
        comparison_df["F1"]
        - BASELINE_RESULTS["F1"]
    ) * 100

    comparison_df["Training Time Reduction (%)"] = (
        1 - comparison_df["Time"] / BASELINE_RESULTS["Time"]
    ) * 100

    print("\n" + "=" * 110)
    print("SVM - FINAL FEATURE SELECTION COMPARISON")
    print("=" * 110)

    print(
        comparison_df.round(4).to_string(
            index=False
        )
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "svm_feature_selection_comparison.csv",
        index=False
    )

    print("\nResults saved to:")
    print(OUTPUT_DIR)

    return comparison_df


if __name__ == "__main__":

    main()