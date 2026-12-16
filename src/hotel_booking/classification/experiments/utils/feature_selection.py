import pandas as pd

from ...models import build_hgb, build_rf
from .evaluate import evaluate_cv



# ==================== HGB EXPERIMENTS ====================

HGB_EXPERIMENTS = {
    "Experiment 1": [],

    "Experiment 2": [
        "has_agent",
        "has_children",
        "is_prev_canceller",
        "total_guests"
    ],

    "Experiment 3": [
        "Adults",
        "Children",
        "Babies",
        "StaysInWeekNights",
        "StaysInWeekendNights",
        "total_guests",
        "has_agent",
        "has_children",
        "is_prev_canceller"
    ]
}


# ==================== RF EXPERIMENTS ====================

RF_EXPERIMENTS = {
    "Experiment 1": [],

    # Remove negative-importance features
    "Experiment 2": [
        "total_nights",
        "StaysInWeekNights",
        "StaysInWeekendNights",
        "total_guests",
        "Adults",
        "Children",
        "has_children"
    ],

    # Remove negative and near-zero importance features
    "Experiment 3": [
        "total_nights",
        "StaysInWeekNights",
        "StaysInWeekendNights",
        "total_guests",
        "Adults",
        "Children",
        "has_children",
        "Babies",
        "has_agent"
    ]
}


# ==================== FEATURE EXPERIMENTS ====================

def run_feature_experiments(
    X_train,
    y_train,
    groups_train,
    model_builder=build_hgb,
    model_name="HistGradientBoosting",
    experiments=HGB_EXPERIMENTS,
    baseline_results=None
):

    comparison = []

    for name, dropped_features in experiments.items():

        print("\n" + "=" * 50)
        print(model_name, "-", name)
        print("=" * 50)

        # Select remaining features
        selected_features = [
            col for col in X_train.columns
            if col not in dropped_features
        ]

        print("Number of features:", len(selected_features))
        print("Dropped features:", dropped_features)

        # Reuse baseline results if available
        if not dropped_features and baseline_results is not None:

            results = baseline_results

        else:

            # Build model with selected features
            model = model_builder(selected_features)

            # Cross-validation
            results = evaluate_cv(
                model,
                X_train,
                y_train,
                groups_train
            )

        # Store results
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

    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 80)
    print(model_name, "- FEATURE SELECTION COMPARISON")
    print("=" * 80)

    print(comparison_df.round(4).to_string(index=False))

    return comparison_df