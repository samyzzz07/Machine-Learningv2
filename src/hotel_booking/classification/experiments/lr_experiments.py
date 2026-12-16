import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from ..preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from ..data_split import split_data
from ..models import build_lr
from .utils.evaluate import evaluate_cv
from .utils.feature_importance import evaluate_feature_importance


# ==================== CONFIGURATION ====================

RUN_FEATURE_IMPORTANCE = True


# ==================== LOGISTIC REGRESSION EXPERIMENTS ====================

def main():

    print("=" * 60)
    print("LOGISTIC REGRESSION - BASELINE")
    print("=" * 60)

    # Step 1: Prepare expanded dataset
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

    # Step 4: Use all 25 features
    all_features = X_train.columns.tolist()

    # Validate feature count
    if len(all_features) != 25:

        raise ValueError(
            "Expected exactly 25 available features."
        )

    # Step 5: Define experiments
    experiments = {
        "LR - Without Balancing": None,
        "LR - With Balancing": "balanced"
    }

    comparison = []

    # Step 6: Evaluate both configurations
    for name, class_weight in experiments.items():

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        print("Number of features:", len(all_features))

        lr = build_lr(
            selected_features=all_features,
            C=1.0,
            class_weight=class_weight
        )

        # Verify that all features are actually used
        preprocessor = lr.named_steps["preprocessor"]

        used_features = [
            col
            for _, _, columns in preprocessor.transformers
            for col in columns
        ]

        if set(used_features) != set(all_features):

            raise ValueError(
                "Some features are missing from the transformer."
            )

        # Cross-validation
        results = evaluate_cv(
            lr,
            X_train,
            y_train,
            groups_train
        )

        # Store results
        comparison.append({
            "Experiment": name,
            "Features": len(all_features),
            "Accuracy": results["test_accuracy"].mean(),
            "Precision": results["test_precision"].mean(),
            "Recall": results["test_recall"].mean(),
            "F1": results["test_f1"].mean(),
            "ROC-AUC": results["test_roc_auc"].mean(),
            "Time": results["fit_time"].mean()
        })

        # Permutation feature importance
        if RUN_FEATURE_IMPORTANCE:

            evaluate_feature_importance(
                results,
                X_train,
                y_train,
                model_name=name
            )

    # Step 7: Display comparison
    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 80)
    print("LOGISTIC REGRESSION BASELINE COMPARISON")
    print("=" * 80)

    print(
        comparison_df.round(4).to_string(
            index=False
        )
    )

    return comparison_df


if __name__ == "__main__":
    main()