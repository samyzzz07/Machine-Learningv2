import pandas as pd

from .utils.feature_importance import evaluate_feature_importance
from ..preprocessing import MakeClassificationCSV, INPUT_PATH
from ..data_split import split_data
from ..models import build_hgb, build_rf
from .utils.evaluate import evaluate_cv


# ==================== EXPERIMENTS ====================

EXPERIMENTS = {
    "Experiment 5": [
        "ADR",
        "DepositType",
        "TotalOfSpecialRequests"
    ],

    "Experiment 8": [
        "TotalOfSpecialRequests"
    ]
}

# ==================== RUN EXPERIMENTS ====================

def run_leakage_experiments():

    # 1. Load original classification dataset
    df = MakeClassificationCSV()

    # 2. Load shared cleaned dataset
    cleaned_df = pd.read_csv(INPUT_PATH)
    cleaned_df.columns = cleaned_df.columns.str.strip()

    # Verify dataset alignment
    assert len(df) == len(cleaned_df)

    assert df["IsCanceled"].equals(
        cleaned_df["IsCanceled"]
    )

    # 3. Preserve original train-test split
    (
        X_train, X_test,
        y_train, y_test,
        groups_train, groups_test
    ) = split_data(df)

    # 4. Define models
    models = {
        "HGB": build_hgb,
        "Random Forest": build_rf
    }

    comparison = []

    # 5. Run experiments for each model
    for model_name, builder in models.items():

        for experiment, added_features in EXPERIMENTS.items():

            print("\n" + "=" * 60)
            print(model_name, "-", experiment)
            print("=" * 60)

            # Start with all 22 original features
            X_experiment = X_train.copy()

            # Restore additional features
            for feature in added_features:

                X_experiment[feature] = cleaned_df.loc[
                    X_train.index, feature
                ]

            print("Added features:", added_features)
            print("Total features:", X_experiment.shape[1])

            # Build a fresh baseline model
            model = builder()

            preprocessor = model.named_steps["preprocessor"]

            transformers = []

            # Update feature transformer
            for name, transformer, columns in preprocessor.transformers:

                columns = list(columns)

                # Additional numerical features
                if name == "numerical":

                    for feature in [
                        "ADR",
                        "TotalOfSpecialRequests",
                        "RequiredCarParkingSpaces"
                    ]:

                        if feature in added_features:
                            columns.append(feature)

                # Additional categorical features
                elif name == "categorical":

                    if "DepositType" in added_features:
                        columns.append("DepositType")

                transformers.append(
                    (name, transformer, columns)
                )

            preprocessor.set_params(
                transformers=transformers
            )

            # Evaluate using cross-validation
            results = evaluate_cv(
                model,
                X_experiment,
                y_train,
                groups_train
            )
            # Calculate permutation feature importance
            importance_df = evaluate_feature_importance(
                results,
                X_experiment,
                y_train,
                model_name=f"{model_name} - {experiment}"
            )
            
            # Store results
            comparison.append({
                "Model": model_name,
                "Experiment": experiment,
                "Features": X_experiment.shape[1],
                "Accuracy": results["test_accuracy"].mean(),
                "Precision": results["test_precision"].mean(),
                "Recall": results["test_recall"].mean(),
                "F1": results["test_f1"].mean(),
                "ROC-AUC": results["test_roc_auc"].mean(),
                "Time": results["fit_time"].mean()
            })

    # 6. Display final comparison
    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 80)
    print("ADDITIONAL FEATURE EXPERIMENTS")
    print("=" * 80)

    print(comparison_df.round(4).to_string(index=False))

    return comparison_df


if __name__ == "__main__":
    run_leakage_experiments()