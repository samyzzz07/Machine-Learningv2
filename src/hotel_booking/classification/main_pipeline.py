import pandas as pd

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

    # Step 3: Define experiments
    experiments = {
        "Without Balancing": None,
        "With Balancing": "balanced"
    }

    comparison = []

    # Step 4: Evaluate both configurations
    for name, class_weight in experiments.items():

        print("\n" + "=" * 50)
        print("RANDOM FOREST -", name)
        print("=" * 50)

        print("Number of features:", len(RF_FEATURES))

        rf = build_rf(
            selected_features=RF_FEATURES,
            class_weight=class_weight
        )

        results = evaluate_cv(
            rf,
            X_train,
            y_train,
            groups_train
        )

        comparison.append({
            "Experiment": name,
            "Accuracy": results["test_accuracy"].mean(),
            "Precision": results["test_precision"].mean(),
            "Recall": results["test_recall"].mean(),
            "F1": results["test_f1"].mean(),
            "ROC-AUC": results["test_roc_auc"].mean(),
            "Time": results["fit_time"].mean()
        })

    # Step 5: Display comparison
    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 80)
    print("CLASS BALANCING COMPARISON")
    print("=" * 80)

    print(comparison_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()