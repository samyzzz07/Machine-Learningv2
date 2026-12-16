import pandas as pd

from ..preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from ..data_split import split_data
from ..models import build_svm
from .utils.evaluate import evaluate_cv
from .utils.feature_importance import evaluate_feature_importance


# ==================== CONFIGURATION ====================

RUN_FEATURE_IMPORTANCE = True  

  
# ==================== SVM EXPERIMENTS ====================

def main():

    print("=" * 60)
    print("SUPPORT VECTOR MACHINE - BASELINE")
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

    # Step 4: Use all 25 features
    all_features = X_train.columns.tolist()

    # Step 5: Define experiments
    experiments = {
        "SVM - Without Balancing": None,
        "SVM - With Balancing": "balanced"
    }

    comparison = []

    # Step 6: Evaluate models
    for name, class_weight in experiments.items():

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        print("Number of features:", len(all_features))

        svm = build_svm(
            selected_features=all_features,
            C=1.0,
            gamma="scale",
            class_weight=class_weight
        )

        results = evaluate_cv(
            svm,
            X_train,
            y_train,
            groups_train
        )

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

        # Optional permutation feature importance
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
    print("SVM BASELINE COMPARISON")
    print("=" * 80)

    print(
        comparison_df.round(4).to_string(
            index=False
        )
    )

    return comparison_df


if __name__ == "__main__":
    main()