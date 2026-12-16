import time

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate


def evaluate_cv_and_test(model, X_train, y_train, groups_train, X_test, y_test):
    """
    1. Run 3-fold StratifiedGroupKFold CV on X_train (matches your evaluate.py).
    2. Fit once on full X_train and evaluate on untouched X_test.
    """
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(cv.split(X_train, y_train, groups_train))

    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=splits,
        scoring=scoring,
        n_jobs=1,
    )

    # Fit on full training data and evaluate on untouched test set
    final_model = clone(model)
    start = time.perf_counter()
    final_model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start

    probs = final_model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    return {
        "CV Acc": float(cv_results["test_accuracy"].mean()),
        "CV F1": float(cv_results["test_f1"].mean()),
        "CV AUC": float(cv_results["test_roc_auc"].mean()),
        "Test Acc": float(accuracy_score(y_test, preds)),
        "Test Prec": float(precision_score(y_test, preds, zero_division=0)),
        "Test Rec": float(recall_score(y_test, preds, zero_division=0)),
        "Test F1": float(f1_score(y_test, preds, zero_division=0)),
        "Test AUC": float(roc_auc_score(y_test, probs)),
        "Test PR-AUC": float(average_precision_score(y_test, probs)),
        "Time (s)": float(fit_time),
    }
