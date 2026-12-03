"""EXP-0003: Untuned XGBoost baseline comparison using locked V1 preprocessing.

Evaluates an untuned ``XGBRegressor`` on the exact same 80/20 split, locked
Version 1 preprocessing (fitted inside each fold), and 5-fold training-only CV
protocol as EXP-0001, and compares results against EXP-0001's
``RandomForestRegressor`` and ``GradientBoostingRegressor`` without modifying
existing baseline artifacts or touching the held-out test set.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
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

EXPERIMENT_ID = "EXP-0003"
MODEL_NAME = "XGBRegressor"
COMPARISON_BASELINES = ("RandomForestRegressor", "GradientBoostingRegressor")
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0003"
EXP_CSV_FILENAME = "exp_0003_cv_results.csv"
EXP_JSON_FILENAME = "exp_0003_cv_results.json"
EXP_MD_FILENAME = "exp_0003_comparison.md"


def build_xgboost_baseline(seed: int = 42) -> XGBRegressor:
    """Return the untuned XGBRegressor baseline compatible with V1 sparse output."""
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )


def _json_safe_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert non-finite sentinel values (e.g. XGBoost missing=nan) to JSON-safe strings."""
    cleaned: dict[str, Any] = {}
    for key, val in params.items():
        if isinstance(val, float) and not math.isfinite(val):
            cleaned[key] = str(val)
        else:
            cleaned[key] = val
    return cleaned


def _extract_effective_xgb_params(fitted_model: XGBRegressor) -> dict[str, Any]:
    """Retrieve actual effective hyperparameters from a fitted XGBoost booster."""
    booster = fitted_model.get_booster()
    cfg = json.loads(booster.save_config())
    gb = cfg.get("learner", {}).get("gradient_booster", {})
    ttp = gb.get("tree_train_param", {})
    obj_name = cfg.get("learner", {}).get("objective", {}).get("name")

    def _num(key: str, cast: type = float) -> Any:
        raw = ttp.get(key)
        return None if raw is None else cast(float(raw))

    return {
        "booster": gb.get("name"),
        "objective": obj_name,
        "tree_method": fitted_model.get_params().get("tree_method"),
        "n_estimators": int(booster.num_boosted_rounds()),
        "max_depth": _num("max_depth", int),
        "learning_rate": round(float(ttp["eta"]), 6) if "eta" in ttp else None,
        "subsample": _num("subsample"),
        "colsample_bytree": _num("colsample_bytree"),
        "colsample_bylevel": _num("colsample_bylevel"),
        "colsample_bynode": _num("colsample_bynode"),
        "min_child_weight": _num("min_child_weight"),
        "gamma": _num("gamma"),
        "reg_alpha": _num("reg_alpha"),
        "reg_lambda": _num("reg_lambda"),
        "max_bin": _num("max_bin", int),
        "grow_policy": ttp.get("grow_policy"),
        "random_state": fitted_model.get_params().get("random_state"),
        "n_jobs": fitted_model.get_params().get("n_jobs"),
    }


def evaluate_xgboost_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    estimator: XGBRegressor | None = None,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run 5-fold training-only CV with in-fold V1 preprocessing for XGBRegressor."""
    model = estimator if estimator is not None else build_xgboost_baseline(seed=seed)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", model),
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
        return_estimator=True,
        error_score="raise",
        n_jobs=1,
    )
    elapsed_s = time.perf_counter() - t0

    fold_rmse = (-cv_out["test_rmse"]).astype(float)
    fold_mae = (-cv_out["test_mae"]).astype(float)
    fold_r2 = cv_out["test_r2"].astype(float)
    fold_fit_time = cv_out["fit_time"].astype(float)
    effective_params = _extract_effective_xgb_params(
        cv_out["estimator"][0].named_steps["model"]
    )

    summary_row = {
        "model": MODEL_NAME,
        "cv_rmse_mean": float(np.mean(fold_rmse)),
        "cv_rmse_std": float(np.std(fold_rmse)),
        "cv_mae_mean": float(np.mean(fold_mae)),
        "cv_mae_std": float(np.std(fold_mae)),
        "cv_r2_mean": float(np.mean(fold_r2)),
        "cv_r2_std": float(np.std(fold_r2)),
        "fit_time_mean_s": float(np.mean(fold_fit_time)),
        "total_cv_time_s": float(elapsed_s),
    }
    model_record = {
        **summary_row,
        "estimator_class": type(model).__name__,
        "estimator_params": _json_safe_params(model.get_params()),
        "effective_hyperparameters": effective_params,
        "fold_rmse": [float(v) for v in fold_rmse],
        "fold_mae": [float(v) for v in fold_mae],
        "fold_r2": [float(v) for v in fold_r2],
        "fold_fit_time_s": [float(v) for v in fold_fit_time],
    }
    return pd.DataFrame([summary_row]), model_record


def _load_exp_0001_baselines(journal_dir: Path) -> dict[str, dict[str, Any]]:
    snap_path = journal_dir / EXPERIMENTS_SUBDIR / "EXP-0001.json"
    if not snap_path.is_file():
        return {}
    payload = json.loads(snap_path.read_text(encoding="utf-8"))
    return {
        m["model"]: m
        for m in payload.get("models", [])
        if m.get("model") in COMPARISON_BASELINES
    }


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0003_markdown(
    xgb_record: dict[str, Any],
    baselines: dict[str, dict[str, Any]],
    *,
    n_train: int,
    n_test: int,
    cv_folds: int,
    seed: int,
) -> str:
    """Format EXP-0003 XGBRegressor results alongside EXP-0001 RF and GBR baselines."""
    lines = [
        "# EXP-0003 — Untuned `XGBRegressor` Baseline vs. EXP-0001 Tree Baselines",
        "",
        f"- **Target:** `{TARGET}` (original ADR units)",
        f"- **Model:** `XGBRegressor(objective='reg:squarederror', tree_method='hist', "
        f"random_state={seed}, n_jobs=-1)` (`xgboost=={xgboost.__version__}`)",
        "- **Preprocessing:** Locked Version 1 (`scale_numeric=False`, `min_frequency=10`, "
        "fitted inside each CV fold)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}`, seed=`{seed}`)",
        f"- **Validation:** {cv_folds}-fold `KFold(shuffle=True, random_state={seed})` "
        "on training set only (held-out test set untouched)",
        "",
        "| Experiment | Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | "
        "CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    rows: list[tuple[str, dict[str, Any]]] = [("EXP-0003", xgb_record)]
    for name in COMPARISON_BASELINES:
        if name in baselines:
            rows.append(("EXP-0001", baselines[name]))
    rows.sort(key=lambda item: item[1]["cv_rmse_mean"])

    for exp_id, rec in rows:
        lines.append(
            f"| {exp_id} | {rec['model']} | "
            f"{rec['cv_rmse_mean']:.4f} ± {rec['cv_rmse_std']:.4f} | "
            f"{rec['cv_mae_mean']:.4f} ± {rec['cv_mae_std']:.4f} | "
            f"{rec['cv_r2_mean']:.4f} ± {rec['cv_r2_std']:.4f} | "
            f"{rec['fit_time_mean_s']:.2f} | {rec['total_cv_time_s']:.2f} |"
        )

    if baselines:
        lines.extend(["", "### Delta (`EXP-0003 XGBRegressor` − `EXP-0001 Baseline`)", ""])
        for name in COMPARISON_BASELINES:
            if name not in baselines:
                continue
            base = baselines[name]
            d_rmse = xgb_record["cv_rmse_mean"] - base["cv_rmse_mean"]
            d_mae = xgb_record["cv_mae_mean"] - base["cv_mae_mean"]
            d_r2 = xgb_record["cv_r2_mean"] - base["cv_r2_mean"]
            lines.append(
                f"- **vs. {name}:** RMSE `{d_rmse:+.4f}`, MAE `{d_mae:+.4f}`, R² `{d_r2:+.4f}`"
            )

    lines.append("")
    return "\n".join(lines)


def _build_reasoning(
    xgb_record: dict[str, Any],
    baselines: dict[str, dict[str, Any]],
) -> str:
    deltas: list[str] = []
    for name in COMPARISON_BASELINES:
        if name not in baselines:
            continue
        base = baselines[name]
        d_rmse = xgb_record["cv_rmse_mean"] - base["cv_rmse_mean"]
        d_mae = xgb_record["cv_mae_mean"] - base["cv_mae_mean"]
        d_r2 = xgb_record["cv_r2_mean"] - base["cv_r2_mean"]
        deltas.append(
            f"vs {name}: ΔRMSE={d_rmse:+.4f}, ΔMAE={d_mae:+.4f}, ΔR²={d_r2:+.4f}"
        )
    delta_text = f" ({'; '.join(deltas)})" if deltas else ""
    return (
        f"Untuned XGBRegressor (xgboost=={xgboost.__version__}) achieved 5-fold CV RMSE "
        f"{xgb_record['cv_rmse_mean']:.4f} ± {xgb_record['cv_rmse_std']:.4f}, "
        f"MAE {xgb_record['cv_mae_mean']:.4f} ± {xgb_record['cv_mae_std']:.4f}, "
        f"R² {xgb_record['cv_r2_mean']:.4f} ± {xgb_record['cv_r2_std']:.4f} "
        f"in {xgb_record['fit_time_mean_s']:.2f}s/fold "
        f"({xgb_record['total_cv_time_s']:.2f}s total){delta_text}. "
        "Marked 'completed' pending review; no hyperparameters tuned and "
        "held-out test set untouched."
    )


def run_exp_0003(
    *,
    data_path: Path = CLEANED_PATH,
    split_path: Path | None = None,
    output_dir: Path = DEFAULT_EXP_OUTPUT_DIR,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
    experiment_id: str = EXPERIMENT_ID,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int | None = None,
    estimator: XGBRegressor | None = None,
    register_in_journal: bool = True,
) -> dict[str, Any]:
    """Execute EXP-0003, save isolated outputs, and optionally register in the journal."""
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

    # Slice training rows only; held-out test rows are never accessed or evaluated.
    train_indices = split_info["train_indices"]
    X_train = X.iloc[train_indices].copy()
    y_train = y.iloc[train_indices].copy()

    results_df, xgb_record = evaluate_xgboost_baseline(
        X_train,
        y_train,
        estimator=estimator,
        cv_folds=cv_folds,
        seed=resolved_seed,
    )

    baselines = _load_exp_0001_baselines(Path(journal_dir))
    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    results_df.to_csv(csv_path, index=False)
    markdown = format_exp_0003_markdown(
        xgb_record,
        baselines,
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
        "stage": "model_comparison",
        "status": "completed",
        "hypothesis": (
            "An untuned XGBRegressor (tree_method='hist') natively consuming V1 sparse features "
            "will outperform default GradientBoostingRegressor on 5-fold CV RMSE and provide a "
            "much faster boosting challenger to RandomForestRegressor."
        ),
        "changes": [
            f"Added xgboost=={xgboost.__version__} (declared as xgboost>=3.0 in pyproject.toml).",
            "Evaluated untuned XGBRegressor(objective='reg:squarederror', tree_method='hist', "
            f"random_state={resolved_seed}, n_jobs=-1) on locked V1 preprocessing.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).",
            "Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).",
            "Preprocessing: Locked Version 1 defaults (scale_numeric=False, min_frequency=10), "
            "fitted strictly inside each CV fold.",
            f"Validation: {cv_folds}-fold KFold(shuffle=True, random_state={resolved_seed}) "
            "on training split only; no hyperparameter tuning.",
        ],
        "preprocessing_settings": {
            "version": "v1",
            "module": "models/shared/preprocessing/regression.py",
            "defaults": {"scale_numeric": False, "min_frequency": 10},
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
        "models": [xgb_record],
        "error": None,
        "decision": "Completed; pending human review before model selection or tuning",
        "reasoning": _build_reasoning(xgb_record, baselines),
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
        description="Run EXP-0003 (untuned XGBRegressor baseline) on 5-fold training CV."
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

    result = run_exp_0003(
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
