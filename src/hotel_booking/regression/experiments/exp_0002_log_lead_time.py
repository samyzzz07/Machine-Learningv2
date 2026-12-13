"""EXP-0002: Controlled test of adding LogLeadTime = log1p(LeadTime).

Preserves Version 1 preprocessing unchanged and evaluates adding a non-negative-
validated ``log1p(LeadTime)`` feature alongside the unmodified ``LeadTime`` on
LinearRegression and RandomForestRegressor using the locked 80/20 split and
5-fold training CV protocol from EXP-0001.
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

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
    EXPERIMENTS_SUBDIR,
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

EXPERIMENT_ID = "EXP-0002"
SELECTED_MODELS = ("LinearRegression", "RandomForestRegressor")
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0002"
EXP_CSV_FILENAME = "exp_0002_cv_results.csv"
EXP_JSON_FILENAME = "exp_0002_cv_results.json"
EXP_MD_FILENAME = "exp_0002_comparison.md"


def _safe_log1p(values: Any) -> np.ndarray:
    """Validate non-negativity and finiteness, then compute log1p(LeadTime)."""
    arr = np.asarray(values, dtype=float)
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"LeadTime contains {n_bad} non-finite values before log1p.")
    if (arr < 0).any():
        min_val = float(np.min(arr))
        raise ValueError(
            f"LeadTime contains negative values (min={min_val}); cannot apply log1p."
        )
    return np.log1p(arr)


def _log_lead_time_feature_names(
    transformer: FunctionTransformer, input_features: Any
) -> np.ndarray:
    del transformer, input_features
    return np.asarray(["LogLeadTime"], dtype=object)


def build_exp_0002_preprocessor() -> Pipeline:
    """Build EXP-0002 preprocessor: exact V1 branches + fold-safe LogLeadTime.

    Reuses V1's ``prepare`` step and all three default V1 ``ColumnTransformer``
    branches unchanged, appending a fourth branch that imputes missing
    ``LeadTime`` using the training-fold median, validates ``LeadTime >= 0``,
    and computes ``log1p(LeadTime)``. Original ``LeadTime`` is untouched.
    """
    v1_pipe = build_preprocessor()
    v1_transformers = list(v1_pipe.named_steps["encode"].transformers)
    log_lead_time_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "log1p",
                FunctionTransformer(
                    _safe_log1p,
                    feature_names_out=_log_lead_time_feature_names,
                ),
            ),
        ]
    )
    encode = ColumnTransformer(
        [
            *v1_transformers,
            ("log_lead_time", log_lead_time_pipe, ["LeadTime"]),
        ]
    )
    return Pipeline(
        [
            ("prepare", v1_pipe.named_steps["prepare"]),
            ("encode", encode),
        ]
    )


def _select_exp_0002_models(seed: int) -> dict[str, Any]:
    baseline_models = build_baseline_models(seed=seed)
    return {name: baseline_models[name] for name in SELECTED_MODELS}


def evaluate_exp_0002_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    models: dict[str, Any] | None = None,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run 5-fold CV on the training split only with in-fold EXP-0002 preprocessing."""
    estimators = models if models is not None else _select_exp_0002_models(seed=seed)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    summary_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for model_name, estimator in estimators.items():
        pipeline = Pipeline(
            [
                ("preprocessor", build_exp_0002_preprocessor()),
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

    results_df = (
        pd.DataFrame(summary_rows)
        .sort_values("cv_rmse_mean", ascending=True)
        .reset_index(drop=True)
    )
    model_records.sort(key=lambda item: item["cv_rmse_mean"])
    return results_df, model_records


def _load_baseline_reference(journal_dir: Path) -> dict[str, dict[str, Any]]:
    snap_path = journal_dir / EXPERIMENTS_SUBDIR / "EXP-0001.json"
    if not snap_path.is_file():
        return {}
    payload = json.loads(snap_path.read_text(encoding="utf-8"))
    return {m["model"]: m for m in payload.get("models", [])}


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0002_markdown(
    results_df: pd.DataFrame,
    baseline_by_model: dict[str, dict[str, Any]],
    *,
    n_train: int,
    n_test: int,
    cv_folds: int,
    seed: int,
) -> str:
    """Format EXP-0002 CV results alongside EXP-0001 baseline deltas."""
    lines = [
        "# EXP-0002 — Adding `LogLeadTime = log1p(LeadTime)` vs. EXP-0001 Baseline",
        "",
        f"- **Target:** `{TARGET}` (original ADR units)",
        "- **Change:** Append `LogLeadTime = log1p(LeadTime)` (validated `LeadTime >= 0` "
        "after fold-median imputation) alongside unmodified V1 features",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}`, seed=`{seed}`)",
        f"- **Validation:** {cv_folds}-fold `KFold(shuffle=True, random_state={seed})` "
        "on training set only (held-out test set untouched)",
        "",
        "| Model | Metric | EXP-0001 (V1) | EXP-0002 (+LogLeadTime) | Delta (EXP-0002 - V1) |",
        "|---|---|---:|---:|---:|",
    ]
    for row in results_df.itertuples(index=False):
        base = baseline_by_model.get(row.model)
        if base:
            d_rmse = row.cv_rmse_mean - base["cv_rmse_mean"]
            d_mae = row.cv_mae_mean - base["cv_mae_mean"]
            d_r2 = row.cv_r2_mean - base["cv_r2_mean"]
            lines.append(
                f"| {row.model} | CV RMSE | "
                f"{base['cv_rmse_mean']:.4f} ± {base['cv_rmse_std']:.4f} | "
                f"{row.cv_rmse_mean:.4f} ± {row.cv_rmse_std:.4f} | {d_rmse:+.4f} |"
            )
            lines.append(
                f"| {row.model} | CV MAE | "
                f"{base['cv_mae_mean']:.4f} ± {base['cv_mae_std']:.4f} | "
                f"{row.cv_mae_mean:.4f} ± {row.cv_mae_std:.4f} | {d_mae:+.4f} |"
            )
            lines.append(
                f"| {row.model} | CV R² | "
                f"{base['cv_r2_mean']:.4f} ± {base['cv_r2_std']:.4f} | "
                f"{row.cv_r2_mean:.4f} ± {row.cv_r2_std:.4f} | {d_r2:+.4f} |"
            )
        else:
            lines.append(
                f"| {row.model} | CV RMSE | N/A | "
                f"{row.cv_rmse_mean:.4f} ± {row.cv_rmse_std:.4f} | N/A |"
            )
            lines.append(
                f"| {row.model} | CV MAE | N/A | "
                f"{row.cv_mae_mean:.4f} ± {row.cv_mae_std:.4f} | N/A |"
            )
            lines.append(
                f"| {row.model} | CV R² | N/A | "
                f"{row.cv_r2_mean:.4f} ± {row.cv_r2_std:.4f} | N/A |"
            )
    lines.append("")
    return "\n".join(lines)


def _build_reasoning(
    model_records: list[dict[str, Any]],
    baseline_by_model: dict[str, dict[str, Any]],
) -> str:
    parts: list[str] = []
    for rec in model_records:
        name = rec["model"]
        base = baseline_by_model.get(name)
        if base:
            d_rmse = rec["cv_rmse_mean"] - base["cv_rmse_mean"]
            d_mae = rec["cv_mae_mean"] - base["cv_mae_mean"]
            d_r2 = rec["cv_r2_mean"] - base["cv_r2_mean"]
            parts.append(
                f"{name}: RMSE {rec['cv_rmse_mean']:.4f} ± {rec['cv_rmse_std']:.4f} "
                f"(Δ={d_rmse:+.4f} vs V1), MAE {rec['cv_mae_mean']:.4f} (Δ={d_mae:+.4f}), "
                f"R² {rec['cv_r2_mean']:.4f} (Δ={d_r2:+.4f})"
            )
        else:
            parts.append(
                f"{name}: RMSE {rec['cv_rmse_mean']:.4f} ± {rec['cv_rmse_std']:.4f}, "
                f"MAE {rec['cv_mae_mean']:.4f}, R² {rec['cv_r2_mean']:.4f}"
            )
    return (
        "5-fold training CV completed with LogLeadTime added alongside unmodified V1 features: "
        + "; ".join(parts)
        + ". Marked 'completed' pending review against promotion criteria; "
        "held-out test set remains untouched."
    )


def run_exp_0002(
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
    """Execute EXP-0002, save isolated outputs, and optionally register in the journal."""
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

    results_df, model_records = evaluate_exp_0002_models(
        X_train,
        y_train,
        models=models,
        cv_folds=cv_folds,
        seed=resolved_seed,
    )

    baseline_by_model = _load_baseline_reference(Path(journal_dir))
    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    results_df.to_csv(csv_path, index=False)
    markdown = format_exp_0002_markdown(
        results_df,
        baseline_by_model,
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
    reasoning = _build_reasoning(model_records, baseline_by_model)

    record = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "recorded_at": timestamp,
        "provenance": "recorded_automatically",
        "stage": "preprocessing",
        "status": "completed",
        "hypothesis": (
            "Adding LogLeadTime = log1p(LeadTime) alongside the unmodified LeadTime feature "
            "may help linear models capture diminishing marginal rate changes at long lead times "
            "and improve 5-fold CV RMSE relative to EXP-0001."
        ),
        "changes": [
            "Added experimental preprocessing branch log_lead_time__LogLeadTime = log1p(LeadTime) "
            "after training-fold median imputation and explicit LeadTime >= 0 validation.",
            "Preserved original LeadTime and all other V1 features and defaults unchanged.",
            "Evaluated LinearRegression and RandomForestRegressor with exact EXP-0001 settings.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).",
            "Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).",
            f"Validation: {cv_folds}-fold KFold(shuffle=True, random_state={resolved_seed}) "
            "on training split only.",
            "Preprocessing fitted strictly inside each CV fold; no hyperparameter tuning.",
        ],
        "preprocessing_settings": {
            "version": "v1_plus_log_lead_time",
            "base_version": "v1",
            "module": "src/hotel_booking/regression/exp_0002_log_lead_time.py",
            "defaults": {"scale_numeric": False, "min_frequency": 10},
            "derived_features_added": ["log_lead_time__LogLeadTime (log1p(LeadTime))"],
            "non_negative_validation": True,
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
        "reasoning": reasoning,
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
        description="Run EXP-0002 (add log1p(LeadTime)) on 5-fold training CV and log to journal."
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

    result = run_exp_0002(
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
