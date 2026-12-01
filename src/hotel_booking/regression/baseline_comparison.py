"""Baseline ADR regression model comparison using Version 1 preprocessing.

Evaluates untuned representative regressors on the cleaned City Hotel (H2)
dataset using a single reproducible 80/20 train/test split and 5-fold
cross-validation on the training split only. The held-out test set is persisted
for future final evaluation and is never touched during CV comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.config import load_config  # noqa: E402
from models.shared.preprocessing.regression import (  # noqa: E402
    CLEANED_PATH,
    FEATURES,
    TARGET,
    build_preprocessor,
    get_xy,
)

DEFAULT_TEST_SIZE = 0.2
DEFAULT_CV_FOLDS = 5
DEFAULT_RESULTS_DIR = REPO_ROOT / "outputs" / "results" / "regression"
DEFAULT_SPLIT_FILENAME = "train_test_split_v1.json"
DEFAULT_CSV_FILENAME = "baseline_v1_cv_results.csv"
DEFAULT_JSON_FILENAME = "baseline_v1_cv_results.json"
DEFAULT_MD_FILENAME = "baseline_v1_comparison.md"
PREPROCESSING_VERSION = "v1"


def default_seed(config_path: Path | None = None) -> int:
    """Read the project random seed from config.yaml, falling back to 42."""
    cfg_path = config_path or (REPO_ROOT / "config.yaml")
    if cfg_path.is_file():
        cfg = load_config(cfg_path)
        return int(cfg.get("random_seed", 42))
    return 42


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _can_stratify_adr_zero(y: pd.Series, test_size: float) -> bool:
    is_zero = (y.to_numpy(dtype=float) == 0.0).astype(int)
    counts = np.bincount(is_zero, minlength=2)
    n_test = int(round(len(y) * test_size))
    n_train = len(y) - n_test
    return bool(
        counts[0] >= 2
        and counts[1] >= 2
        and n_test >= 2
        and n_train >= 2
    )


def _validate_split_indices(
    train_indices: list[int],
    test_indices: list[int],
    n_rows: int,
) -> None:
    train_set = set(train_indices)
    test_set = set(test_indices)
    if len(train_set) != len(train_indices) or len(test_set) != len(test_indices):
        raise ValueError("Saved split contains duplicate row indices.")
    if train_set & test_set:
        raise ValueError("Saved split has overlapping train and test indices.")
    if len(train_set) + len(test_set) != n_rows:
        raise ValueError(
            f"Saved split covers {len(train_set) + len(test_set)} rows, expected {n_rows}."
        )
    expected = set(range(n_rows))
    if (train_set | test_set) != expected:
        raise ValueError("Saved split indices do not match 0..n_rows-1.")


def get_or_create_split(
    y: pd.Series,
    split_path: Path,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = 42,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Load an existing train/test split or create and persist a reproducible one."""
    n_rows = len(y)
    dataset_hash = _file_sha256(dataset_path) if dataset_path and dataset_path.is_file() else None

    if split_path.is_file():
        payload = json.loads(split_path.read_text(encoding="utf-8"))
        if payload.get("n_rows") != n_rows:
            raise ValueError(
                f"Saved split at {split_path} expects {payload.get('n_rows')} rows, "
                f"but dataset has {n_rows} rows."
            )
        if dataset_hash and payload.get("dataset_sha256") not in (None, dataset_hash):
            raise ValueError(
                f"Saved split at {split_path} was created for a different dataset hash."
            )
        if float(payload.get("test_size", -1)) != float(test_size):
            raise ValueError(
                f"Saved split test_size={payload.get('test_size')} != requested {test_size}."
            )
        if int(payload.get("random_state", -1)) != int(seed):
            raise ValueError(
                f"Saved split random_state={payload.get('random_state')} != requested {seed}."
            )
        _validate_split_indices(payload["train_indices"], payload["test_indices"], n_rows)
        return payload

    all_indices = np.arange(n_rows, dtype=int)
    use_stratify = _can_stratify_adr_zero(y, test_size)
    stratify_labels = (y.to_numpy(dtype=float) == 0.0).astype(int) if use_stratify else None

    train_idx, test_idx = train_test_split(
        all_indices,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=stratify_labels,
    )
    train_list = [int(i) for i in train_idx]
    test_list = [int(i) for i in test_idx]
    _validate_split_indices(train_list, test_list, n_rows)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_path": str(dataset_path) if dataset_path is not None else None,
        "dataset_sha256": dataset_hash,
        "target": TARGET,
        "n_rows": n_rows,
        "n_train": len(train_list),
        "n_test": len(test_list),
        "test_size": float(test_size),
        "random_state": int(seed),
        "stratify": "ADR == 0" if use_stratify else None,
        "train_indices": train_list,
        "test_indices": test_list,
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_baseline_models(seed: int = 42) -> dict[str, RegressorMixin]:
    """Return untuned representative regressors compatible with V1 sparse output.

    GradientBoostingRegressor is used as the boosting baseline because it
    natively accepts the sparse csr_matrix produced by Version 1 preprocessing
    (unlike HistGradientBoostingRegressor, which requires dense input).
    """
    return {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=seed),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=seed),
        "RandomForestRegressor": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=seed),
    }


def evaluate_baseline_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    models: dict[str, RegressorMixin] | None = None,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Run K-fold CV on the training split only with in-fold V1 preprocessing."""
    estimators = models if models is not None else build_baseline_models(seed=seed)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    summary_rows: list[dict[str, Any]] = []
    fold_details: dict[str, dict[str, Any]] = {}

    for model_name, estimator in estimators.items():
        # Version 1 preprocessing with exact default parameters, fitted inside each fold.
        pipeline = Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        t0 = time.perf_counter()
        cv_out = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            error_score="raise",
            n_jobs=1,
        )
        elapsed_s = time.perf_counter() - t0

        fold_rmse = (-cv_out["test_rmse"]).astype(float)
        fold_mae = (-cv_out["test_mae"]).astype(float)
        fold_r2 = cv_out["test_r2"].astype(float)
        fold_fit_time = cv_out["fit_time"].astype(float)

        summary_rows.append(
            {
                "model": model_name,
                "cv_rmse_mean": float(np.mean(fold_rmse)),
                "cv_rmse_std": float(np.std(fold_rmse)),
                "cv_mae_mean": float(np.mean(fold_mae)),
                "cv_mae_std": float(np.std(fold_mae)),
                "cv_r2_mean": float(np.mean(fold_r2)),
                "cv_r2_std": float(np.std(fold_r2)),
                "fit_time_mean_s": float(np.mean(fold_fit_time)),
                "total_cv_time_s": float(elapsed_s),
            }
        )
        fold_details[model_name] = {
            "estimator_class": type(estimator).__name__,
            "estimator_params": estimator.get_params(),
            "fold_rmse": [float(v) for v in fold_rmse],
            "fold_mae": [float(v) for v in fold_mae],
            "fold_r2": [float(v) for v in fold_r2],
            "fold_fit_time_s": [float(v) for v in fold_fit_time],
        }

    results_df = (
        pd.DataFrame(summary_rows)
        .sort_values("cv_rmse_mean", ascending=True)
        .reset_index(drop=True)
    )
    return results_df, fold_details


def format_comparison_markdown(
    results_df: pd.DataFrame,
    *,
    n_train: int,
    n_test: int,
    cv_folds: int,
    seed: int,
    split_path: Path,
) -> str:
    """Format the baseline CV comparison table as readable Markdown."""
    lines = [
        "# ADR Regression — Baseline Model Comparison (Preprocessing Version 1)",
        "",
        f"- **Target:** `{TARGET}` (original ADR units)",
        (
            "- **Preprocessing:** Version 1 (`models/shared/preprocessing/regression.py`, "
            "defaults: `scale_numeric=False`, `min_frequency=10`, fitted inside each CV fold)"
        ),
        (
            f"- **Split:** 80/20 train/test (`train={n_train}`, `test={n_test}`, "
            f"seed=`{seed}`, split file=`{split_path.name}`)"
        ),
        (
            f"- **Validation:** {cv_folds}-fold "
            f"`KFold(shuffle=True, random_state={seed})` on training set only"
        ),
        "- **Test set status:** Held out and untouched",
        "",
        (
            "| Rank | Model | CV RMSE (mean ± std) | CV MAE (mean ± std) "
            "| CV R² (mean ± std) | Mean Fold Fit (s) |"
        ),
        "|---:|---|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(results_df.itertuples(index=False), start=1):
        lines.append(
            f"| {rank} | {row.model} | "
            f"{row.cv_rmse_mean:.4f} ± {row.cv_rmse_std:.4f} | "
            f"{row.cv_mae_mean:.4f} ± {row.cv_mae_std:.4f} | "
            f"{row.cv_r2_mean:.4f} ± {row.cv_r2_std:.4f} | "
            f"{row.fit_time_mean_s:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_baseline_comparison(
    *,
    data_path: Path = CLEANED_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    split_path: Path | None = None,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int | None = None,
    models: dict[str, RegressorMixin] | None = None,
) -> dict[str, Any]:
    """Run the full baseline CV comparison and save artifacts to results_dir."""
    resolved_seed = default_seed() if seed is None else int(seed)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    resolved_split_path = split_path or (results_dir / DEFAULT_SPLIT_FILENAME)

    df = pd.read_csv(data_path)
    X, y = get_xy(df)

    split_info = get_or_create_split(
        y,
        resolved_split_path,
        test_size=test_size,
        seed=resolved_seed,
        dataset_path=Path(data_path),
    )

    # Slice training rows only; the test indices are intentionally never used here.
    train_indices = split_info["train_indices"]
    X_train = X.iloc[train_indices].copy()
    y_train = y.iloc[train_indices].copy()

    results_df, fold_details = evaluate_baseline_models(
        X_train,
        y_train,
        models=models,
        cv_folds=cv_folds,
        seed=resolved_seed,
    )

    csv_path = results_dir / DEFAULT_CSV_FILENAME
    json_path = results_dir / DEFAULT_JSON_FILENAME
    md_path = results_dir / DEFAULT_MD_FILENAME

    results_df.to_csv(csv_path, index=False)

    markdown = format_comparison_markdown(
        results_df,
        n_train=split_info["n_train"],
        n_test=split_info["n_test"],
        cv_folds=cv_folds,
        seed=resolved_seed,
        split_path=resolved_split_path,
    )
    md_path.write_text(markdown, encoding="utf-8")

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "experiment": "adr_regression_baseline_comparison",
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_defaults": {
            "scale_numeric": False,
            "min_frequency": 10,
        },
        "target": TARGET,
        "n_input_features": len(FEATURES),
        "features": list(FEATURES),
        "dataset_path": str(Path(data_path).resolve()),
        "split_path": str(resolved_split_path.resolve()),
        "split_summary": {
            "n_rows": split_info["n_rows"],
            "n_train": split_info["n_train"],
            "n_test": split_info["n_test"],
            "test_size": split_info["test_size"],
            "random_state": split_info["random_state"],
            "stratify": split_info["stratify"],
        },
        "cv_protocol": {
            "splitter": "KFold",
            "n_splits": cv_folds,
            "shuffle": True,
            "random_state": resolved_seed,
            "preprocessing_fitted_inside_fold": True,
            "hyperparameter_tuning": False,
            "test_set_evaluated": False,
        },
        "summary": results_df.to_dict(orient="records"),
        "fold_details": fold_details,
        "artifacts": {
            "split_json": str(resolved_split_path),
            "results_csv": str(csv_path),
            "results_json": str(json_path),
            "comparison_md": str(md_path),
        },
    }
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run untuned baseline ADR regression 5-fold CV comparison (Version 1 preprocessing)."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=CLEANED_PATH,
        help=f"Path to cleaned dataset CSV (default: {CLEANED_PATH})",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Directory for split and CV outputs (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--split-path",
        type=Path,
        default=None,
        help="Optional explicit path for the reusable train/test split JSON.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=default_seed(),
        help="Random seed for split, CV, and models (default from config.yaml).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        help=f"Number of CV folds on the training split (default: {DEFAULT_CV_FOLDS}).",
    )
    args = parser.parse_args(argv)

    report = run_baseline_comparison(
        data_path=args.data,
        results_dir=args.results_dir,
        split_path=args.split_path,
        cv_folds=args.cv_folds,
        seed=args.seed,
    )
    md_path = Path(report["artifacts"]["comparison_md"])
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved split:   {report['artifacts']['split_json']}")
    print(f"Saved CSV:     {report['artifacts']['results_csv']}")
    print(f"Saved JSON:    {report['artifacts']['results_json']}")
    print(f"Saved summary: {report['artifacts']['comparison_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
