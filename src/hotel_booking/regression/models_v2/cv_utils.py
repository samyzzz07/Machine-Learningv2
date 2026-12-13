"""Shared 5-fold CV utilities for V2 regression models (training split ONLY).

All model training and CV evaluation runs strictly on ``regression_v2_train.csv``
(train-only cleaned profiles, 0.00% twin overlap with the untrimmed V1-anchored holdout).
The held-out test CSV is never loaded or evaluated here and is guarded by both filename
and SHA-256 verification against ``regression_v2_metadata.json``.
"""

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
from sklearn.model_selection import KFold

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
    """Verify split file SHA-256 against ``regression_v2_metadata.json`` when present."""
    resolved = Path(path).resolve()
    file_sha = _sha256_file(resolved)
    if not metadata_path.exists():
        return file_sha

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    files = meta.get("files", {})
    train_sha = files.get("train_sha256")
    test_sha = files.get("test_sha256")
    full_sha = files.get("full_sha256")

    if expected_role == "train":
        if test_sha and file_sha == test_sha:
            raise ValueError(
                f"SHA-256 mismatch: '{resolved.name}' matches the held-out test split hash."
            )
        if full_sha and file_sha == full_sha:
            raise ValueError(
                f"SHA-256 mismatch: '{resolved.name}' matches the combined full dataset hash."
            )
        if resolved == V2_TRAIN_PATH.resolve() and train_sha and file_sha != train_sha:
            raise ValueError(
                f"SHA-256 mismatch: '{resolved.name}' does not match recorded train_sha256 "
                f"in {metadata_path.name}."
            )
    elif expected_role == "test":
        if train_sha and file_sha == train_sha:
            raise ValueError(
                f"SHA-256 mismatch: '{resolved.name}' matches the training split hash."
            )
        if resolved == (V2_TRAIN_PATH.parent / "regression_v2_test.csv").resolve():
            if test_sha and file_sha != test_sha:
                raise ValueError(
                    f"SHA-256 mismatch: '{resolved.name}' does not match recorded test_sha256 "
                    f"in {metadata_path.name}."
                )
    return file_sha


def load_v2_train_xy(
    train_path: Path = V2_TRAIN_PATH,
    *,
    metadata_path: Path = V2_METADATA_PATH,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load ONLY the V2 training split (verified by filename and SHA-256) and return (X, y)."""
    path = Path(train_path)
    if "test" in path.name.lower():
        raise ValueError(
            f"Refusing to load test file '{path.name}' during CV training/evaluation."
        )
    verify_v2_split_integrity(path, expected_role="train", metadata_path=metadata_path)
    df = pd.read_csv(path)
    return extract_v2_xy(df)


def run_v2_cv(
    pipeline_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    model_name: str,
    model_params: dict[str, Any] | None = None,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Run strict fold-local KFold CV and log Train RMSE, Val RMSE, Gap, MAE, and R²."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_arr = y.to_numpy(dtype=float)

    train_rmses: list[float] = []
    val_rmses: list[float] = []
    val_maes: list[float] = []
    val_r2s: list[float] = []
    fold_seconds: list[float] = []

    t_total = time.perf_counter()
    for tr_idx, val_idx in kf.split(X):
        t_fold = time.perf_counter()
        pipe = pipeline_factory()
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_val, y_val = X.iloc[val_idx], y_arr[val_idx]

        pipe.fit(X_tr, y_tr)
        tr_preds = np.asarray(pipe.predict(X_tr), dtype=float)
        val_preds = np.asarray(pipe.predict(X_val), dtype=float)

        train_rmses.append(float(root_mean_squared_error(y_tr, tr_preds)))
        val_rmses.append(float(root_mean_squared_error(y_val, val_preds)))
        val_maes.append(float(mean_absolute_error(y_val, val_preds)))
        val_r2s.append(float(r2_score(y_val, val_preds)))
        fold_seconds.append(round(time.perf_counter() - t_fold, 3))

    total_seconds = round(time.perf_counter() - t_total, 2)
    train_rmse_mean = float(np.mean(train_rmses))
    val_rmse_mean = float(np.mean(val_rmses))

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "stage": "baseline_untuned",
        "params": dict(model_params or {}),
        "cv_protocol": {
            "splitter": "KFold",
            "n_splits": n_splits,
            "shuffle": True,
            "random_state": random_state,
            "n_train_rows": len(X),
            "test_set_accessed": False,
        },
        "metrics": {
            "train_rmse_mean": train_rmse_mean,
            "val_rmse_mean": val_rmse_mean,
            "val_rmse_std": float(np.std(val_rmses, ddof=1)) if n_splits > 1 else 0.0,
            "overfit_gap_rmse": val_rmse_mean - train_rmse_mean,
            "val_mae_mean": float(np.mean(val_maes)),
            "val_mae_std": float(np.std(val_maes, ddof=1)) if n_splits > 1 else 0.0,
            "val_r2_mean": float(np.mean(val_r2s)),
            "val_r2_std": float(np.std(val_r2s, ddof=1)) if n_splits > 1 else 0.0,
            "total_seconds": total_seconds,
        },
        "folds": {
            "train_rmse": train_rmses,
            "val_rmse": val_rmses,
            "val_mae": val_maes,
            "val_r2": val_r2s,
            "seconds": fold_seconds,
        },
    }


def save_cv_summary(summary: dict[str, Any], output_path: Path) -> Path:
    """Save a CV summary JSON report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_path
