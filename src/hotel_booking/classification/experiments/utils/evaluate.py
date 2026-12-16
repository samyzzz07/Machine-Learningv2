from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)


def evaluate_cv(model, X_train, y_train, groups_train):

    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    splits = list(
        cv.split(X_train, y_train, groups_train)
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=splits,
        scoring=scoring,
        n_jobs=1,
        return_estimator=True
    )

    results["validation_indices"] = [
        val_idx for _, val_idx in splits
    ]

    print("\nCross-validation results:")
    print("-" * 50)

    for metric in scoring:

        scores = results["test_" + metric]

        print(
            f"{metric}: "
            f"{scores.mean():.4f} "
            f"(+/- {scores.std():.4f})"
        )

    print(
        f"\nAverage training time: "
        f"{results['fit_time'].mean():.2f} seconds"
    )

    return results