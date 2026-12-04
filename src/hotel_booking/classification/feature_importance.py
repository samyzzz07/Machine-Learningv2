import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

def evaluate_feature_importance(
    cv_results, X_train, y_train,
    model_name="HistGradientBoosting"
):
    all_importances = []

    for i, (model, val_idx) in enumerate(zip(
        cv_results["estimator"],
        cv_results["validation_indices"]
    )):

        print(f"\nEvaluating importance for fold {i + 1}")

        X_val = X_train.iloc[val_idx]
        y_val = y_train.iloc[val_idx]

        result = permutation_importance(
            model,
            X_val,
            y_val,
            scoring="roc_auc",
            n_repeats=3,
            random_state=42,
            n_jobs=1
        )

        all_importances.append(result.importances)

    # Combine results from all folds
    all_importances = np.concatenate(
        all_importances, axis=1
    )

    importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": all_importances.mean(axis=1),
        "Std": all_importances.std(axis=1)
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    print("\nFeature Importance:")
    print("=" * 60)
    print(importance_df.to_string(index=False))

    # Plot feature importance
    plt.figure(figsize=(10, 9))

    plt.barh(
        importance_df["Feature"],
        importance_df["Importance"],
        xerr=importance_df["Std"]
    )

    plt.gca().invert_yaxis()

    plt.axvline(0, linestyle="--")

    plt.xlabel("Decrease in ROC-AUC")
    plt.ylabel("Feature")
    plt.title(f"{model_name} - Permutation Importance")

    plt.tight_layout()

    # Create output directory
    ROOT = Path(__file__).resolve().parents[3]

    output_dir = ROOT / "outputs/figures/classification"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename
    filename = model_name.lower().replace(" ", "_")

    # Save graph
    plt.savefig(
        output_dir / f"{filename}_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Save numerical importance values
    importance_df.to_csv(
        output_dir / f"{filename}_importance.csv",
        index=False
    )

    plt.show()
    plt.close()

    return importance_df