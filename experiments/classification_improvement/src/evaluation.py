"""Standardized evaluation metrics and comparison-table formatting."""

import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Compute all required binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "PR-AUC": float(average_precision_score(y_true, y_prob)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-score": float(f1_score(y_true, y_pred, zero_division=0)),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    }


def evaluate_cv_oof(estimator, X_train, y_train, cv_splits, return_oof: bool = False):
    """
    Fit estimator inside each CV fold and compute out-of-fold (OOF) predictions
    and per-fold mean/std metrics, strictly preventing preprocessing leakage.
    """
    oof_probs = np.zeros(len(X_train), dtype=float)
    fold_roc = []
    fold_pr = []
    fold_acc = []
    fold_prec = []
    fold_rec = []
    fold_f1 = []
    fit_times = []
    infer_times = []

    for tr_idx, val_idx in cv_splits:
        model = clone(estimator)
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        probs = model.predict_proba(X_va)[:, 1]
        infer_times.append(time.perf_counter() - t1)

        oof_probs[val_idx] = probs
        m = compute_metrics(y_va, probs)
        fold_roc.append(m["ROC-AUC"])
        fold_pr.append(m["PR-AUC"])
        fold_acc.append(m["Accuracy"])
        fold_prec.append(m["Precision"])
        fold_rec.append(m["Recall"])
        fold_f1.append(m["F1-score"])

    summary = {
        "CV ROC-AUC": float(np.mean(fold_roc)),
        "CV ROC-AUC std": float(np.std(fold_roc)),
        "CV PR-AUC": float(np.mean(fold_pr)),
        "CV Accuracy": float(np.mean(fold_acc)),
        "CV Precision": float(np.mean(fold_prec)),
        "CV Recall": float(np.mean(fold_rec)),
        "CV F1-score": float(np.mean(fold_f1)),
        "Training time (s)": float(np.mean(fit_times)),
        "Inference time (s)": float(np.mean(infer_times)),
    }
    if return_oof:
        return summary, oof_probs
    return summary


def evaluate_on_test(estimator, X_train, y_train, X_test, y_test, threshold: float = 0.5):
    """Fit on full training set and evaluate once on untouched test set."""
    model = clone(estimator)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_probs = model.predict_proba(X_test)[:, 1]
    infer_time = time.perf_counter() - t1

    metrics = compute_metrics(y_test, test_probs, threshold=threshold)
    metrics["Full Train time (s)"] = float(train_time)
    metrics["Test Inference time (s)"] = float(infer_time)
    return metrics, test_probs, model


def optimize_threshold_oof(y_true, oof_probs, metric: str = "f1") -> tuple[float, float]:
    """Find best classification threshold strictly on OOF predictions."""
    thresholds = np.linspace(0.15, 0.85, 141)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        preds = (oof_probs >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, preds, zero_division=0)
        else:
            score = accuracy_score(y_true, preds)
        if score > best_score:
            best_score = float(score)
            best_t = float(t)
    return best_t, best_score
