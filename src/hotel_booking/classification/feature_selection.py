import pandas as pd

from .models import build_hgb
from .evaluate import evaluate_cv


EXPERIMENTS = {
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


def run_feature_experiments(
    X_train, y_train, groups_train
):

    comparison = []

    for name, dropped_features in EXPERIMENTS.items():

        print("\n" + "=" * 50)
        print(name)
        print("=" * 50)

        # Remove unnecessary features
        X_selected = X_train.drop(
            columns=dropped_features
        )

        print("Number of features:", X_selected.shape[1])
        print("Dropped features:", dropped_features)

        # Build a new HGB model
        model = build_hgb()

        # Update the transformer to use remaining features
        preprocessor = model.named_steps["preprocessor"]

        transformers = []

        for label, transformer, columns in preprocessor.transformers:

            remaining = [
                col for col in columns
                if col in X_selected.columns
            ]

            if remaining:
                transformers.append(
                    (label, transformer, remaining)
                )

        preprocessor.set_params(
            transformers=transformers
        )

        # Evaluate the selected features
        results = evaluate_cv(
            model,
            X_selected,
            y_train,
            groups_train
        )

        comparison.append({
            "Experiment": name,
            "Features": X_selected.shape[1],
            "Accuracy": results["test_accuracy"].mean(),
            "Precision": results["test_precision"].mean(),
            "Recall": results["test_recall"].mean(),
            "F1": results["test_f1"].mean(),
            "ROC-AUC": results["test_roc_auc"].mean(),
            "Time": results["fit_time"].mean()
        })

    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 80)
    print("FEATURE SELECTION COMPARISON")
    print("=" * 80)

    print(comparison_df.round(4).to_string(index=False))

    return comparison_df