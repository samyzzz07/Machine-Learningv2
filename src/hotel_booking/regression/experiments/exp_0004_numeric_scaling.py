"""EXP-0004: Controlled test of numeric feature scaling for linear models.

Compares ``Ridge`` and ``LinearRegression`` under two V1 preprocessing
conditions using ``build_preprocessor(scale_numeric=False)`` (reference) vs.
``build_preprocessor(scale_numeric=True)`` (StandardScaler applied only to the
9 numeric features; one-hot categorical features remain unscaled), fitted
strictly inside each of the 5 training CV folds from EXP-0001.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.regression.baseline_comparison import (  # noqa: E402
    DEFAULT_CV_FOLDS,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SPLIT_FILENAME,
    DEFAULT_TEST_SIZE,
    build_baseline_models,
    default_seed,
    get_or_create_split,
)
from hotel_booking.regression.experiments.experiment_journal import (  # noqa: E402
    DEFAULT_JOURNAL_DIR,
    capture_reproducibility_context,
    register_experiment,
)
from models.shared.preprocessing.regression import (  # noqa: E402
    CLEANED_PATH,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
    get_xy,
)

EXPERIMENT_ID = "EXP-0004"
SELECTED_MODELS = ("Ridge", "LinearRegression")
SCALING_CONDITIONS = (False, True)
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0004"
EXP_CSV_FILENAME = "exp_0004_cv_results.csv"
EXP_JSON_FILENAME = "exp_0004_cv_results.json"
EXP_MD_FILENAME = "exp_0004_comparison.md"


def _condition_label(model_name: str, scale_numeric: bool) -> str:
    return f"{model_name} (scale_numeric={scale_numeric})"


def _select_linear_models(seed: int) -> dict[str, Any]:
    baseline_models = build_baseline_models(seed=seed)
    return {name: baseline_models[name] for name in SELECTED_MODELS}


def evaluate_numeric_scaling(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    models: dict[str, Any] | None = None,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate Ridge and LinearRegression with scale_numeric=False and True via 5-fold CV."""
    estimators = models if models is not None else _select_linear_models(seed=seed)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    summary_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for model_name, estimator in estimators.items():
        for scale_numeric in SCALING_CONDITIONS:
            label = _condition_label(model_name, scale_numeric)
            pipeline = Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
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

            row = {
                "model": label,
                "base_model": model_name,
                "scale_numeric": scale_numeric,
                "cv_rmse_mean": float(np.mean(fold_rmse)),
                "cv_rmse_std": float(np.std(fold_rmse)),
                "cv_mae_mean": float(np.mean(fold_mae)),
                "cv_mae_std": float(np.std(fold_mae)),
                "cv_r2_mean": float(np.mean(fold_r2)),
                "cv_r2_std": float(np.std(fold_r2)),
                "fit_time_mean_s": float(np.mean(fold_fit_time)),
                "total_cv_time_s": float(elapsed_s),
            }
            summary_rows.append(row)
            model_records.append(
                {
                    **row,
                    "estimator_class": type(estimator).__name__,
                    "estimator_params": estimator.get_params(),
                    "fold_rmse": [float(v) for v in fold_rmse],
                    "fold_mae": [float(v) for v in fold_mae],
                    "fold_r2": [float(v) for v in fold_r2],
                    "fold_fit_time_s": [float(v) for v in fold_fit_time],
                }
            )

    results_df = pd.DataFrame(summary_rows)
    return results_df, model_records


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0004_markdown(
    model_records: list[dict[str, Any]],
    *,
    n_train: int,
    n_test: int,
    cv_folds: int,
    seed: int,
) -> str:
    """Format side-by-side reference vs. scaled metrics and deltas for each linear model."""
    by_pair = {(r["base_model"], r["scale_numeric"]): r for r in model_records}
    lines = [
        "# EXP-0004 — Numeric Feature Scaling (`StandardScaler`) for Linear Models",
        "",
        f"- **Target:** `{TARGET}` (original ADR units)",
        "- **Comparison:** V1 `build_preprocessor(scale_numeric=False)` (reference) vs. "
        "`build_preprocessor(scale_numeric=True)` (scales 9 numeric features only; "
        "one-hot categoricals remain unscaled)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}`, seed=`{seed}`)",
        f"- **Validation:** {cv_folds}-fold `KFold(shuffle=True, random_state={seed})` "
        "on training set only (held-out test set untouched)",
        "",
        "| Model | Metric | Reference (`scale_numeric=False`) | Scaled (`scale_numeric=True`) | "
        "Delta (Scaled − Ref) |",
        "|---|---|---:|---:|---:|",
    ]
    for model_name in SELECTED_MODELS:
        ref = by_pair.get((model_name, False))
        scaled = by_pair.get((model_name, True))
        if ref is None or scaled is None:
            continue
        lines.append(
            f"| {model_name} | CV RMSE | "
            f"{ref['cv_rmse_mean']:.4f} ± {ref['cv_rmse_std']:.4f} | "
            f"{scaled['cv_rmse_mean']:.4f} ± {scaled['cv_rmse_std']:.4f} | "
            f"{scaled['cv_rmse_mean'] - ref['cv_rmse_mean']:+.4f} |"
        )
        lines.append(
            f"| {model_name} | CV MAE | "
            f"{ref['cv_mae_mean']:.4f} ± {ref['cv_mae_std']:.4f} | "
            f"{scaled['cv_mae_mean']:.4f} ± {scaled['cv_mae_std']:.4f} | "
            f"{scaled['cv_mae_mean'] - ref['cv_mae_mean']:+.4f} |"
        )
        lines.append(
            f"| {model_name} | CV R² | "
            f"{ref['cv_r2_mean']:.4f} ± {ref['cv_r2_std']:.4f} | "
            f"{scaled['cv_r2_mean']:.4f} ± {scaled['cv_r2_std']:.4f} | "
            f"{scaled['cv_r2_mean'] - ref['cv_r2_mean']:+.4f} |"
        )
        lines.append(
            f"| {model_name} | Mean Fold Fit (s) | "
            f"{ref['fit_time_mean_s']:.2f} | {scaled['fit_time_mean_s']:.2f} | "
            f"{scaled['fit_time_mean_s'] - ref['fit_time_mean_s']:+.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _build_reasoning(model_records: list[dict[str, Any]]) -> str:
    by_pair = {(r["base_model"], r["scale_numeric"]): r for r in model_records}
    parts: list[str] = []
    for name in SELECTED_MODELS:
        ref = by_pair.get((name, False))
        scaled = by_pair.get((name, True))
        if ref and scaled:
            d_rmse = scaled["cv_rmse_mean"] - ref["cv_rmse_mean"]
            d_mae = scaled["cv_mae_mean"] - ref["cv_mae_mean"]
            d_r2 = scaled["cv_r2_mean"] - ref["cv_r2_mean"]
            parts.append(
                f"{name}: RMSE {ref['cv_rmse_mean']:.4f} -> {scaled['cv_rmse_mean']:.4f} "
                f"(Δ={d_rmse:+.4f}), MAE Δ={d_mae:+.4f}, R² Δ={d_r2:+.4f}"
            )
    return (
        "Controlled 5-fold training CV comparison of scale_numeric=False vs scale_numeric=True "
        "on V1 preprocessing (one-hot categoricals unscaled): "
        + "; ".join(parts)
        + ". Status kept 'completed' pending review; held-out test set remains untouched."
    )


def run_exp_0004(
    *,
    data_path: Path = CLEANED_PATH,
    split_path: Path | None = None,
    output_dir: Path = DEFAULT_EXP_OUTPUT_DIR,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
    experiment_id: str = EXPERIMENT_ID,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int | None = None,
    models: dict[str, Any] | None = None,
    register_in_journal: bool = True,
) -> dict[str, Any]:
    """Execute EXP-0004, save isolated outputs, and optionally register in the journal."""
    resolved_seed = default_seed() if seed is None else int(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_split_path = split_path or (DEFAULT_RESULTS_DIR / DEFAULT_SPLIT_FILENAME)

    df = pd.read_csv(data_path)
    X, y = get_xy(df)

    split_info = get_or_create_split(
        y,
        resolved_split_path,
        test_size=test_size,
        seed=resolved_seed,
        dataset_path=Path(data_path),
    )

    # Slice training rows only; held-out test indices are never accessed or evaluated.
    train_indices = split_info["train_indices"]
    X_train = X.iloc[train_indices].copy()
    y_train = y.iloc[train_indices].copy()

    results_df, model_records = evaluate_numeric_scaling(
        X_train,
        y_train,
        models=models,
        cv_folds=cv_folds,
        seed=resolved_seed,
    )

    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    results_df.to_csv(csv_path, index=False)
    markdown = format_exp_0004_markdown(
        model_records,
        n_train=split_info["n_train"],
        n_test=split_info["n_test"],
        cv_folds=cv_folds,
        seed=resolved_seed,
    )
    md_path.write_text(markdown, encoding="utf-8")

    timestamp = datetime.now().isoformat(timespec="seconds")
    repro = capture_reproducibility_context(
        dataset_path=Path(data_path),
        split_path=resolved_split_path,
        include_environment=True,
    )

    record = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "recorded_at": timestamp,
        "provenance": "recorded_automatically",
        "stage": "preprocessing",
        "status": "completed",
        "hypothesis": (
            "Standardizing the 9 numeric features inside each CV fold may improve Ridge "
            "regression CV RMSE by equalizing L2 regularization across disparate numeric scales, "
            "while leaving LinearRegression (control) predictions essentially unchanged."
        ),
        "changes": [
            "Enabled existing V1 parameter build_preprocessor(scale_numeric=True), applying "
            "StandardScaler after median imputation on the 9 numeric features only while keeping "
            "one-hot encoded categorical features unscaled.",
            "Evaluated Ridge and LinearRegression under both scale_numeric=False (reference) and "
            "scale_numeric=True with identical untuned hyperparameters.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).",
            "Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).",
            "Preprocessing base: Locked V1 (min_frequency=10, 19 input features); shared "
            "regression.py unmodified.",
            f"Validation: {cv_folds}-fold KFold(shuffle=True, random_state={resolved_seed}) "
            "on training split only; StandardScaler fitted strictly inside each training fold.",
            "No hyperparameter tuning.",
        ],
        "preprocessing_settings": {
            "version": "v1_numeric_scaling_comparison",
            "base_version": "v1",
            "module": "models/shared/preprocessing/regression.py",
            "conditions_compared": [
                {"scale_numeric": False, "min_frequency": 10},
                {"scale_numeric": True, "min_frequency": 10},
            ],
            "scaled_features": list(NUMERIC_FEATURES),
            "categorical_features_scaled": False,
            "n_input_features": len(FEATURES),
            "features": list(FEATURES),
        },
        "split_metadata": {
            "created_at": split_info.get("created_at"),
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
        "reproducibility": repro,
        "models": model_records,
        "error": None,
        "decision": "Completed; pending human review before accepting or rejecting",
        "reasoning": _build_reasoning(model_records),
        "artifacts": {
            "split_json": _to_repo_relative(resolved_split_path),
            "results_csv": _to_repo_relative(csv_path),
            "results_json": _to_repo_relative(json_path),
            "comparison_md": _to_repo_relative(md_path),
        },
    }
    json_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    journal_paths: dict[str, Path] | None = None
    if register_in_journal:
        journal_paths = register_experiment(record, journal_dir=journal_dir)

    return {
        "record": record,
        "results_df": results_df,
        "output_paths": {
            "results_csv": csv_path,
            "results_json": json_path,
            "comparison_md": md_path,
        },
        "journal_paths": journal_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EXP-0004 (numeric scaling comparison for Ridge and LinearRegression)."
    )
    parser.add_argument("--data", type=Path, default=CLEANED_PATH)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXP_OUTPUT_DIR)
    parser.add_argument("--journal-dir", type=Path, default=DEFAULT_JOURNAL_DIR)
    parser.add_argument("--seed", type=int, default=default_seed())
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument(
        "--no-journal",
        action="store_true",
        help="Run and save outputs without registering in docs/regression_journal.",
    )
    args = parser.parse_args(argv)

    result = run_exp_0004(
        data_path=args.data,
        split_path=args.split_path,
        output_dir=args.output_dir,
        journal_dir=args.journal_dir,
        cv_folds=args.cv_folds,
        seed=args.seed,
        register_in_journal=not args.no_journal,
    )
    print(result["output_paths"]["comparison_md"].read_text(encoding="utf-8"))
    for label, path in result["output_paths"].items():
        print(f"[{label}] {path}")
    if result["journal_paths"]:
        for label, path in result["journal_paths"].items():
            print(f"[journal:{label}] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
