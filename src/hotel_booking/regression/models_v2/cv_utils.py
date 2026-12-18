"""Shared cross-validation utilities for V2 regression models (training data only)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from hotel_booking.leakage.audit import run_leakage_checks
from hotel_booking.leakage.guards import (
    assert_disjoint_splits,
    booking_dates_from_features,
    checkout_dates_from_features,
    get_cv_splitter,
    near_duplicate_groups,
)
from hotel_booking.leakage.report import write_leakage_report
from hotel_booking.regression.dataset_v2 import (
    V2_METADATA_PATH,
    V2_TRAIN_PATH,
    _sha256_file,
)
from hotel_booking.regression.preprocessing_v2 import extract_v2_xy

REPO_ROOT = Path(__file__).resolve().parents[4]
V2_MODEL_RESULTS_DIR = REPO_ROOT / "outputs" / "results" / "regression" / "v2_models"
DEFAULT_CV_FOLDS = 5
DEFAULT_RANDOM_STATE = 42


def verify_v2_split_integrity(
    path: Path,
    *,
    expected_role: str,
    metadata_path: Path = V2_METADATA_PATH,
) -> str:
    """Check a split's hash against metadata when metadata is available."""
    path = Path(path).resolve()
    file_sha = _sha256_file(path)

    if not metadata_path.exists():
        return file_sha

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    files = metadata.get("files", {})
    train_sha = files.get("train_sha256")
    test_sha = files.get("test_sha256")
    full_sha = files.get("full_sha256")

    if expected_role == "train":
        if test_sha and file_sha == test_sha:
            raise ValueError(f"SHA-256 mismatch: '{path.name}' matches the held-out test split hash.")
        if full_sha and file_sha == full_sha:
            raise ValueError(f"SHA-256 mismatch: '{path.name}' matches the combined full dataset hash.")
        if path == V2_TRAIN_PATH.resolve() and train_sha and file_sha != train_sha:
            raise ValueError(
                f"SHA-256 mismatch: '{path.name}' does not match recorded train_sha256 "
                f"in {metadata_path.name}."
            )
    elif expected_role == "test":
        if train_sha and file_sha == train_sha:
            raise ValueError(f"SHA-256 mismatch: '{path.name}' matches the training split hash.")
        expected_test_path = (V2_TRAIN_PATH.parent / "regression_v2_test.csv").resolve()
        if path == expected_test_path and test_sha and file_sha != test_sha:
            raise ValueError(
                f"SHA-256 mismatch: '{path.name}' does not match recorded test_sha256 "
                f"in {metadata_path.name}."
            )

    return file_sha


def load_v2_train_xy(
    train_path: Path = V2_TRAIN_PATH,
    *,
    metadata_path: Path = V2_METADATA_PATH,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the verified training split and return features and target."""
    path = Path(train_path)
    if "test" in path.name.lower():
        raise ValueError(f"Refusing to load test file '{path.name}' during CV training/evaluation.")

    verify_v2_split_integrity(path, expected_role="train", metadata_path=metadata_path)
    return extract_v2_xy(pd.read_csv(path))


def run_v2_cv(
    pipeline_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    model_name: str,
    model_params: dict[str, Any] | None = None,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    cv_mode: str = "kfold",
    grouping_mode: str = "v2",
    feature_contract: str = "v2",
    split_mode: str = "v2",
    enforce_leakage: str = "warn",
    min_train_checkout_days: int = 365,
    leakage_report_dir: Path | None = None,
) -> dict[str, Any]:
    """Run fold-local CV using KFold, GroupKFold, or forward chaining."""
    groups = near_duplicate_groups(X, grouping_mode=grouping_mode)
    booking_dates = booking_dates_from_features(X)
    checkout_dates = checkout_dates_from_features(X)

    if cv_mode == "forward_chaining":
        splitter = get_cv_splitter(
            "forward_chaining",
            n_splits=n_splits,
            dates=booking_dates,
            checkout_dates=checkout_dates,
            min_train_checkout_days=min_train_checkout_days,
            seed=random_state,
        )
        fold_splits = list(splitter.split(X, y, groups))
        splitter_name = "ForwardChainingSplit"
    elif cv_mode == "group_kfold":
        unique_groups = len(np.unique(groups))
        effective_splits = min(n_splits, max(2, int(unique_groups)))
        splitter = get_cv_splitter("group_kfold", n_splits=effective_splits, seed=random_state)
        fold_splits = list(splitter.split(X, y, groups))
        splitter_name = "GroupKFold"
    else:
        splitter = get_cv_splitter("kfold", n_splits=n_splits, seed=random_state)
        fold_splits = list(splitter.split(X))
        splitter_name = "KFold"

    leakage_audit = run_leakage_checks(
        X,
        X.iloc[:0],
        y,
        None,
        folds=fold_splits,
        feature_contract=feature_contract,
        split_mode=split_mode,
        grouping_mode=grouping_mode,
        cv_mode=cv_mode,
        enforce_mode=enforce_leakage,
        check_untrimmed_test=False,
    )
    if leakage_report_dir is not None:
        write_leakage_report(leakage_audit, leakage_report_dir)

    y_array = y.to_numpy(dtype=float)
    train_rmses: list[float] = []
    val_rmses: list[float] = []
    val_maes: list[float] = []
    val_r2s: list[float] = []
    fold_seconds: list[float] = []

    start_time = time.perf_counter()
    for train_idx, val_idx in fold_splits:
        if cv_mode in ("group_kfold", "forward_chaining"):
            assert_disjoint_splits(
                groups[train_idx],
                groups[val_idx],
                label_a="cv_train_fold",
                label_b="cv_val_fold",
            )

        fold_start = time.perf_counter()
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y_array[val_idx]

        pipeline = pipeline_factory()
        pipeline.fit(X_train, y_train)
        train_predictions = np.asarray(pipeline.predict(X_train), dtype=float)
        val_predictions = np.asarray(pipeline.predict(X_val), dtype=float)

        train_rmses.append(float(root_mean_squared_error(y_train, train_predictions)))
        val_rmses.append(float(root_mean_squared_error(y_val, val_predictions)))
        val_maes.append(float(mean_absolute_error(y_val, val_predictions)))
        val_r2s.append(float(r2_score(y_val, val_predictions)))
        fold_seconds.append(round(time.perf_counter() - fold_start, 3))

    fold_count = len(val_rmses)
    total_seconds = round(time.perf_counter() - start_time, 2)
    train_rmse_mean = float(np.mean(train_rmses))
    val_rmse_mean = float(np.mean(val_rmses))

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "stage": "baseline_untuned",
        "params": dict(model_params or {}),
        "cv_protocol": {
            "splitter": splitter_name,
            "cv_mode": cv_mode,
            "grouping_mode": grouping_mode,
            "n_splits": len(fold_splits),
            "shuffle": cv_mode == "kfold",
            "random_state": random_state,
            "n_train_rows": len(X),
            "test_set_accessed": False,
        },
        "metrics": {
            "train_rmse_mean": train_rmse_mean,
            "val_rmse_mean": val_rmse_mean,
            "val_rmse_std": float(np.std(val_rmses, ddof=1)) if fold_count > 1 else 0.0,
            "overfit_gap_rmse": val_rmse_mean - train_rmse_mean,
            "val_mae_mean": float(np.mean(val_maes)),
            "val_mae_std": float(np.std(val_maes, ddof=1)) if fold_count > 1 else 0.0,
            "val_r2_mean": float(np.mean(val_r2s)),
            "val_r2_std": float(np.std(val_r2s, ddof=1)) if fold_count > 1 else 0.0,
            "total_seconds": total_seconds,
        },
        "folds": {
            "train_rmse": train_rmses,
            "val_rmse": val_rmses,
            "val_mae": val_maes,
            "val_r2": val_r2s,
            "seconds": fold_seconds,
        },
        "leakage_audit": leakage_audit,
    }


def save_cv_summary(summary: dict[str, Any], output_path: Path) -> Path:
    """Write a CV summary to a JSON file and return its path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_path
