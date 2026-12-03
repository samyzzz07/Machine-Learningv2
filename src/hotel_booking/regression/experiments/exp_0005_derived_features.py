"""EXP-0005: Derived booking features (TotalNights, TotalGuests) for tree models.

Compares ``XGBRegressor`` and ``RandomForestRegressor`` under two preprocessing
conditions on the locked 80/20 split and 5-fold training-only CV protocol:
1. Reference: locked Version 1 preprocessing (19 input features, defaults).
2. Experiment: V1 preprocessing plus ``TotalNights`` and ``TotalGuests``
   computed inside each CV fold after median imputation of the five component
   booking-time columns, leaving all original V1 columns untouched.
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
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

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
from hotel_booking.regression.experiments.exp_0003_xgboost_baseline import (  # noqa: E402
    _extract_effective_xgb_params,
    _json_safe_params,
    build_xgboost_baseline,
)
from hotel_booking.regression.experiments.experiment_journal import (  # noqa: E402
    DEFAULT_JOURNAL_DIR,
    capture_reproducibility_context,
    register_experiment,
)
from models.shared.preprocessing.regression import (  # noqa: E402
    CLEANED_PATH,
    FEATURES,
    TARGET,
    build_preprocessor,
    get_xy,
)

EXPERIMENT_ID = "EXP-0005"
MODEL_ORDER = ("XGBRegressor", "RandomForestRegressor")
FEATURE_VARIANTS = (False, True)  # False = V1 reference, True = V1 + Derived
DERIVED_SOURCE_COLUMNS = [
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
]
DERIVED_FEATURE_NAMES = ("TotalNights", "TotalGuests")
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0005"
EXP_CSV_FILENAME = "exp_0005_cv_results.csv"
EXP_JSON_FILENAME = "exp_0005_cv_results.json"
EXP_MD_FILENAME = "exp_0005_comparison.md"


def _compute_derived_totals(values: Any) -> np.ndarray:
    """Compute [TotalNights, TotalGuests] from imputed component columns.

    Expected column order matches ``DERIVED_SOURCE_COLUMNS``:
    [StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies].
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != len(DERIVED_SOURCE_COLUMNS):
        raise ValueError(
            f"Expected 2-D array with {len(DERIVED_SOURCE_COLUMNS)} columns, got {arr.shape}."
        )
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"Derived-feature inputs contain {n_bad} non-finite values.")
    total_nights = arr[:, 0] + arr[:, 1]
    total_guests = arr[:, 2] + arr[:, 3] + arr[:, 4]
    return np.column_stack([total_nights, total_guests])


def _derived_feature_names_out(
    transformer: FunctionTransformer, input_features: Any
) -> np.ndarray:
    del transformer, input_features
    return np.asarray(DERIVED_FEATURE_NAMES, dtype=object)


def build_exp_0005_preprocessor() -> Pipeline:
    """Build EXP-0005 preprocessor: exact V1 branches + fold-safe derived totals.

    Reuses V1's ``prepare`` step and all three default V1 ``ColumnTransformer``
    branches unchanged, appending a ``derived`` branch that imputes missing
    component values with each training fold's median (consistent with V1's
    numeric imputer) before computing ``TotalNights`` and ``TotalGuests``.
    """
    v1_pipe = build_preprocessor()
    v1_transformers = list(v1_pipe.named_steps["encode"].transformers)
    derived_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "totals",
                FunctionTransformer(
                    _compute_derived_totals,
                    feature_names_out=_derived_feature_names_out,
                ),
            ),
        ]
    )
    encode = ColumnTransformer(
        [
            *v1_transformers,
            ("derived", derived_pipe, DERIVED_SOURCE_COLUMNS),
        ]
    )
    return Pipeline(
        [
            ("prepare", v1_pipe.named_steps["prepare"]),
            ("encode", encode),
        ]
    )


def _condition_label(model_name: str, with_derived: bool) -> str:
    tag = "V1 + Derived" if with_derived else "V1"
    return f"{model_name} ({tag})"


def build_exp_0005_models(seed: int = 42) -> dict[str, Any]:
    """Return untuned XGBRegressor and RandomForestRegressor with EXP-0001/0003 settings."""
    rf = build_baseline_models(seed=seed)["RandomForestRegressor"]
    xgb = build_xgboost_baseline(seed=seed)
    return {
        "XGBRegressor": xgb,
        "RandomForestRegressor": rf,
    }


def evaluate_exp_0005_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    models: dict[str, Any] | None = None,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int = 42,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate all four (model x feature-set) configurations via 5-fold training CV."""
    estimators = models if models is not None else build_exp_0005_models(seed=seed)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    summary_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for model_name, estimator in estimators.items():
        for with_derived in FEATURE_VARIANTS:
            label = _condition_label(model_name, with_derived)
            if verbose:
                print(f"Running {cv_folds}-fold CV: {label} ...", flush=True)
            preprocessor = build_exp_0005_preprocessor() if with_derived else build_preprocessor()
            pipeline = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("model", estimator),
                ]
            )
            is_xgb = isinstance(estimator, XGBRegressor)
            t0 = time.perf_counter()
            cv_out = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=False,
                return_estimator=is_xgb,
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
                "with_derived_features": with_derived,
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

            record_entry: dict[str, Any] = {
                **row,
                "estimator_class": type(estimator).__name__,
                "estimator_params": _json_safe_params(estimator.get_params()),
                "fold_rmse": [float(v) for v in fold_rmse],
                "fold_mae": [float(v) for v in fold_mae],
                "fold_r2": [float(v) for v in fold_r2],
                "fold_fit_time_s": [float(v) for v in fold_fit_time],
            }
            if is_xgb:
                record_entry["effective_hyperparameters"] = _extract_effective_xgb_params(
                    cv_out["estimator"][0].named_steps["model"]
                )
            model_records.append(record_entry)

            if verbose:
                print(
                    f"  Done {label}: RMSE={row['cv_rmse_mean']:.4f} ± {row['cv_rmse_std']:.4f}, "
                    f"MAE={row['cv_mae_mean']:.4f}, R²={row['cv_r2_mean']:.4f}, "
                    f"total={elapsed_s:.2f}s",
                    flush=True,
                )

    return pd.DataFrame(summary_rows), model_records


def _pct_delta(new_val: float, ref_val: float) -> float:
    if ref_val == 0:
        return 0.0
    return ((new_val - ref_val) / abs(ref_val)) * 100.0


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0005_markdown(
    model_records: list[dict[str, Any]],
    *,
    n_train: int,
    n_test: int,
    cv_folds: int,
    seed: int,
) -> str:
    """Format within-model comparisons (each model against its own V1 reference)."""
    by_pair = {(r["base_model"], r["with_derived_features"]): r for r in model_records}
    lines = [
        "# EXP-0005 — Derived Booking Features (`TotalNights`, `TotalGuests`) for Tree Models",
        "",
        f"- **Target:** `{TARGET}` (original ADR units)",
        "- **Derived features added (post-imputation inside each CV fold):** "
        "`TotalNights = StaysInWeekendNights + StaysInWeekNights`, "
        "`TotalGuests = Adults + Children + Babies` (all 19 original V1 features preserved)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}`, seed=`{seed}`)",
        f"- **Validation:** {cv_folds}-fold `KFold(shuffle=True, random_state={seed})` "
        "on training set only (held-out test set untouched)",
        "",
        "Each model is compared **only against its own V1 reference configuration**.",
        "",
        "| Model | Metric | Reference (V1) | V1 + Derived | Abs Delta | % Change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model_name in MODEL_ORDER:
        ref = by_pair.get((model_name, False))
        der = by_pair.get((model_name, True))
        if ref is None or der is None:
            continue
        for label, m_key, s_key in (
            ("CV RMSE", "cv_rmse_mean", "cv_rmse_std"),
            ("CV MAE", "cv_mae_mean", "cv_mae_std"),
            ("CV R²", "cv_r2_mean", "cv_r2_std"),
        ):
            abs_d = der[m_key] - ref[m_key]
            pct_d = _pct_delta(der[m_key], ref[m_key])
            lines.append(
                f"| {model_name} | {label} | "
                f"{ref[m_key]:.4f} ± {ref[s_key]:.4f} | "
                f"{der[m_key]:.4f} ± {der[s_key]:.4f} | "
                f"{abs_d:+.4f} | {pct_d:+.2f}% |"
            )
        fit_d = der["fit_time_mean_s"] - ref["fit_time_mean_s"]
        fit_pct = _pct_delta(der["fit_time_mean_s"], ref["fit_time_mean_s"])
        lines.append(
            f"| {model_name} | Mean Fold Fit (s) | "
            f"{ref['fit_time_mean_s']:.2f} | {der['fit_time_mean_s']:.2f} | "
            f"{fit_d:+.2f} | {fit_pct:+.2f}% |"
        )
        tot_d = der["total_cv_time_s"] - ref["total_cv_time_s"]
        tot_pct = _pct_delta(der["total_cv_time_s"], ref["total_cv_time_s"])
        lines.append(
            f"| {model_name} | Total CV Time (s) | "
            f"{ref['total_cv_time_s']:.2f} | {der['total_cv_time_s']:.2f} | "
            f"{tot_d:+.2f} | {tot_pct:+.2f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def _build_reasoning(model_records: list[dict[str, Any]]) -> str:
    by_pair = {(r["base_model"], r["with_derived_features"]): r for r in model_records}
    parts: list[str] = []
    for name in MODEL_ORDER:
        ref = by_pair.get((name, False))
        der = by_pair.get((name, True))
        if ref and der:
            d_rmse = der["cv_rmse_mean"] - ref["cv_rmse_mean"]
            p_rmse = _pct_delta(der["cv_rmse_mean"], ref["cv_rmse_mean"])
            d_mae = der["cv_mae_mean"] - ref["cv_mae_mean"]
            d_r2 = der["cv_r2_mean"] - ref["cv_r2_mean"]
            parts.append(
                f"{name}: RMSE {ref['cv_rmse_mean']:.4f} -> {der['cv_rmse_mean']:.4f} "
                f"(Δ={d_rmse:+.4f}, {p_rmse:+.2f}%), ΔMAE={d_mae:+.4f}, ΔR²={d_r2:+.4f}"
            )
    return (
        "Within-model 5-fold training CV comparison of V1 vs V1 + (TotalNights, TotalGuests): "
        + "; ".join(parts)
        + ". Marked 'completed' pending human review; held-out test set remains untouched."
    )


def run_exp_0005(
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
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute EXP-0005, save isolated outputs, and optionally register in the journal."""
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

    results_df, model_records = evaluate_exp_0005_models(
        X_train,
        y_train,
        models=models,
        cv_folds=cv_folds,
        seed=resolved_seed,
        verbose=verbose,
    )

    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    results_df.to_csv(csv_path, index=False)
    markdown = format_exp_0005_markdown(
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
    if isinstance(repro.get("package_versions"), dict):
        repro["package_versions"]["xgboost"] = xgboost.__version__

    record = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "recorded_at": timestamp,
        "provenance": "recorded_automatically",
        "stage": "preprocessing",
        "status": "completed",
        "hypothesis": (
            "Adding TotalNights = StaysInWeekendNights + StaysInWeekNights and "
            "TotalGuests = Adults + Children + Babies may improve tree-model CV RMSE "
            "by allowing direct axis-aligned splits on total stay duration and party size."
        ),
        "changes": [
            "Added isolated EXP-0005 preprocessor appending derived__TotalNights and "
            "derived__TotalGuests after fold-median imputation of the 5 component columns.",
            "Preserved all 19 original V1 features and defaults unchanged.",
            "Compared XGBRegressor and RandomForestRegressor each against its own V1 reference "
            "using identical untuned hyperparameters.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).",
            "Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).",
            "Base preprocessing: Locked V1 defaults (scale_numeric=False, min_frequency=10); "
            "shared regression.py unmodified.",
            f"Validation: {cv_folds}-fold KFold(shuffle=True, random_state={resolved_seed}) "
            "on training split only; all preprocessing fitted inside each CV fold.",
            "No hyperparameter tuning.",
        ],
        "preprocessing_settings": {
            "version": "v1_plus_derived_totals",
            "base_version": "v1",
            "module": "src/hotel_booking/regression/exp_0005_derived_features.py",
            "defaults": {"scale_numeric": False, "min_frequency": 10},
            "derived_features_added": {
                "derived__TotalNights": "StaysInWeekendNights + StaysInWeekNights",
                "derived__TotalGuests": "Adults + Children + Babies",
            },
            "imputation_order": "fold_median_imputation_before_summation",
            "source_columns_preserved": True,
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
        description="Run EXP-0005 (TotalNights and TotalGuests for XGBRegressor and RandomForest)."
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

    result = run_exp_0005(
        data_path=args.data,
        split_path=args.split_path,
        output_dir=args.output_dir,
        journal_dir=args.journal_dir,
        cv_folds=args.cv_folds,
        seed=args.seed,
        register_in_journal=not args.no_journal,
        verbose=True,
    )
    print()
    print(result["output_paths"]["comparison_md"].read_text(encoding="utf-8"))
    for label, path in result["output_paths"].items():
        print(f"[{label}] {path}")
    if result["journal_paths"]:
        for label, path in result["journal_paths"].items():
            print(f"[journal:{label}] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
