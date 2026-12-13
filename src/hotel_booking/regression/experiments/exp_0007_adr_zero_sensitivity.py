"""EXP-0007: ADR-zero sensitivity analysis under 5-fold GroupKFold.

Compares training on all training rows vs. excluding ``ADR == 0`` rows from
each fold's training partition only (never from validation folds) for the two
leading tree configurations (``XGBRegressor`` and ``RandomForestRegressor``
with V1 + ``TotalNights`` / ``TotalGuests``). Evaluates every trained fold on
identical complete validation folds and reports MAE, MSE, RMSE, and R² for:
- All validation bookings (``all_val``)
- Positive-ADR validation bookings (``positive_adr_val``, ``ADR > 0``)
- Zero-ADR validation bookings (``zero_adr_val``, ``ADR == 0``)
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
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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
    build_baseline_models,
    default_seed,
    get_or_create_split,
)
from hotel_booking.regression.experiments.exp_0003_xgboost_baseline import (  # noqa: E402
    _extract_effective_xgb_params,
    _json_safe_params,
    build_xgboost_baseline,
)
from hotel_booking.regression.experiments.exp_0005_derived_features import (  # noqa: E402
    build_exp_0005_preprocessor,
)
from hotel_booking.regression.experiments.exp_0006_grouped_cv import (  # noqa: E402
    build_and_verify_grouped_folds,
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
    get_xy,
)

EXPERIMENT_ID = "EXP-0007"
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0007"
EXP_CSV_FILENAME = "exp_0007_cv_results.csv"
EXP_SUBSET_CSV_FILENAME = "exp_0007_subset_metrics.csv"
EXP_JSON_FILENAME = "exp_0007_cv_results.json"
EXP_MD_FILENAME = "exp_0007_comparison.md"

MODEL_ORDER = ("XGBRegressor", "RandomForestRegressor")
TRAIN_CONDITIONS: tuple[tuple[str, bool], ...] = (
    ("all_train", False),
    ("positive_adr_train", True),
)
SUBSET_NAMES = ("all_val", "positive_adr_val", "zero_adr_val")


def _config_label(model_name: str, condition_key: str) -> str:
    return f"{model_name} (V1 + Derived, {condition_key})"


def _build_estimators(seed: int) -> dict[str, Any]:
    baselines = build_baseline_models(seed=seed)
    return {
        "XGBRegressor": build_xgboost_baseline(seed=seed),
        "RandomForestRegressor": baselines["RandomForestRegressor"],
    }


def compute_subset_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute MAE, MSE, RMSE, and R² independently on one validation subset.

    Returns ``r2=None`` when target variance is zero (e.g., the ``ADR == 0``
    subset where ``SS_tot == 0`` and R² is mathematically undefined).
    """
    n_rows = int(len(y_true))
    if n_rows == 0:
        return {
            "n_rows": 0,
            "mae": None,
            "mse": None,
            "rmse": None,
            "r2": None,
            "r2_undefined_reason": "empty_subset",
        }
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    if np.all(y_true == y_true[0]):
        return {
            "n_rows": n_rows,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": None,
            "r2_undefined_reason": "zero_target_variance",
        }
    return {
        "n_rows": n_rows,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
        "r2_undefined_reason": None,
    }


def _aggregate_subset_folds(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate independently computed fold-level MAE, MSE, RMSE, and R²."""
    nonempty = [m for m in fold_metrics if m["n_rows"] > 0]
    counts = [int(m["n_rows"]) for m in fold_metrics]
    if not nonempty:
        return {
            "n_nonempty_folds": 0,
            "fold_n_rows": counts,
            "total_rows": 0,
            "mae_mean": None,
            "mae_std": None,
            "mse_mean": None,
            "mse_std": None,
            "rmse_mean": None,
            "rmse_std": None,
            "r2_mean": None,
            "r2_std": None,
            "fold_mae": [],
            "fold_mse": [],
            "fold_rmse": [],
            "fold_r2": [],
            "r2_note": "No observations in this subset.",
        }

    fold_mae = [float(m["mae"]) for m in nonempty]
    fold_mse = [float(m["mse"]) for m in nonempty]
    fold_rmse = [float(m["rmse"]) for m in nonempty]
    r2_vals = [m["r2"] for m in nonempty]
    all_r2_defined = all(v is not None for v in r2_vals)

    return {
        "n_nonempty_folds": len(nonempty),
        "fold_n_rows": counts,
        "total_rows": int(sum(counts)),
        "mae_mean": float(np.mean(fold_mae)),
        "mae_std": float(np.std(fold_mae)),
        "mse_mean": float(np.mean(fold_mse)),
        "mse_std": float(np.std(fold_mse)),
        "rmse_mean": float(np.mean(fold_rmse)),
        "rmse_std": float(np.std(fold_rmse)),
        "r2_mean": float(np.mean(r2_vals)) if all_r2_defined else None,
        "r2_std": float(np.std(r2_vals)) if all_r2_defined else None,
        "fold_mae": fold_mae,
        "fold_mse": fold_mse,
        "fold_rmse": fold_rmse,
        "fold_r2": [float(v) for v in r2_vals] if all_r2_defined else None,
        "r2_note": (
            None
            if all_r2_defined
            else "R² is mathematically undefined on ADR == 0 rows because total target variance "
            "(SS_tot) is zero."
        ),
    }


def evaluate_adr_zero_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fold_digest: str,
    seed: int = 42,
    estimators: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate all_train vs positive_adr_train on identical complete GroupKFold validation sets."""
    y_arr = y_train.to_numpy(dtype=float)
    if (y_arr < 0).any():
        raise ValueError("Training target contains negative ADR values.")

    model_pool = estimators if estimators is not None else _build_estimators(seed=seed)

    summary_rows: list[dict[str, Any]] = []
    subset_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for model_name in MODEL_ORDER:
        if model_name not in model_pool:
            continue
        base_estimator = model_pool[model_name]
        base_pipeline = Pipeline(
            [
                ("preprocessor", build_exp_0005_preprocessor()),
                ("model", base_estimator),
            ]
        )
        is_xgb = isinstance(base_estimator, XGBRegressor)

        for condition_key, exclude_zero_train in TRAIN_CONDITIONS:
            label = _config_label(model_name, condition_key)
            if verbose:
                print(f"Running 5-fold GroupKFold: {label} ...", flush=True)

            fold_subset_results: dict[str, list[dict[str, Any]]] = {
                s: [] for s in SUBSET_NAMES
            }
            fold_fit_times: list[float] = []
            fold_counts: list[dict[str, int]] = []
            effective_xgb_params: dict[str, Any] | None = None

            t_all0 = time.perf_counter()
            for fold_idx, (tr_idx, val_idx) in enumerate(folds, start=1):
                if exclude_zero_train:
                    pos_mask = y_arr[tr_idx] > 0.0
                    fit_idx = tr_idx[pos_mask]
                    n_excluded = int((~pos_mask).sum())
                else:
                    fit_idx = tr_idx
                    n_excluded = 0

                if len(fit_idx) == 0:
                    raise ValueError(f"Fold {fold_idx} has zero training rows after filtering.")

                # Validation indices are NEVER filtered under any condition.
                y_val = y_arr[val_idx]
                pos_val_mask = y_val > 0.0
                zero_val_mask = y_val == 0.0

                fold_pipe = clone(base_pipeline)
                t_fit0 = time.perf_counter()
                fold_pipe.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
                fit_s = time.perf_counter() - t_fit0
                fold_fit_times.append(float(fit_s))

                if is_xgb and effective_xgb_params is None:
                    effective_xgb_params = _extract_effective_xgb_params(
                        fold_pipe.named_steps["model"]
                    )

                y_pred = np.asarray(fold_pipe.predict(X_train.iloc[val_idx]), dtype=float)

                fold_subset_results["all_val"].append(compute_subset_metrics(y_val, y_pred))
                fold_subset_results["positive_adr_val"].append(
                    compute_subset_metrics(y_val[pos_val_mask], y_pred[pos_val_mask])
                )
                fold_subset_results["zero_adr_val"].append(
                    compute_subset_metrics(y_val[zero_val_mask], y_pred[zero_val_mask])
                )
                fold_counts.append(
                    {
                        "fold": fold_idx,
                        "n_train_rows_available": int(len(tr_idx)),
                        "n_train_rows_excluded_zero_adr": n_excluded,
                        "n_train_rows_used": int(len(fit_idx)),
                        "n_val_rows_all": int(len(val_idx)),
                        "n_val_rows_positive_adr": int(pos_val_mask.sum()),
                        "n_val_rows_zero_adr": int(zero_val_mask.sum()),
                    }
                )
            total_s = time.perf_counter() - t_all0

            agg_subsets = {
                s: _aggregate_subset_folds(fold_subset_results[s]) for s in SUBSET_NAMES
            }
            all_agg = agg_subsets["all_val"]

            summary_row = {
                "model": label,
                "base_model": model_name,
                "train_condition": condition_key,
                "exclude_zero_adr_in_train": exclude_zero_train,
                "cv_rmse_mean": all_agg["rmse_mean"],
                "cv_rmse_std": all_agg["rmse_std"],
                "cv_mse_mean": all_agg["mse_mean"],
                "cv_mse_std": all_agg["mse_std"],
                "cv_mae_mean": all_agg["mae_mean"],
                "cv_mae_std": all_agg["mae_std"],
                "cv_r2_mean": all_agg["r2_mean"],
                "cv_r2_std": all_agg["r2_std"],
                "fit_time_mean_s": float(np.mean(fold_fit_times)),
                "total_cv_time_s": float(total_s),
            }
            summary_rows.append(summary_row)

            for subset_name in SUBSET_NAMES:
                sub = agg_subsets[subset_name]
                subset_rows.append(
                    {
                        "model": label,
                        "base_model": model_name,
                        "train_condition": condition_key,
                        "eval_subset": subset_name,
                        "total_val_rows": sub["total_rows"],
                        "n_nonempty_folds": sub["n_nonempty_folds"],
                        "rmse_mean": sub["rmse_mean"],
                        "rmse_std": sub["rmse_std"],
                        "mse_mean": sub["mse_mean"],
                        "mse_std": sub["mse_std"],
                        "mae_mean": sub["mae_mean"],
                        "mae_std": sub["mae_std"],
                        "r2_mean": sub["r2_mean"],
                        "r2_std": sub["r2_std"],
                    }
                )

            entry: dict[str, Any] = {
                **summary_row,
                "estimator_class": type(base_estimator).__name__,
                "estimator_params": _json_safe_params(base_estimator.get_params()),
                "fold_assignment_digest": fold_digest,
                "fit_time_definition": (
                    "per-fold Pipeline.fit wall-clock seconds including in-fold preprocessing"
                ),
                "fold_rmse": all_agg["fold_rmse"],
                "fold_mse": all_agg["fold_mse"],
                "fold_mae": all_agg["fold_mae"],
                "fold_r2": all_agg["fold_r2"],
                "fold_fit_time_s": fold_fit_times,
                "fold_training_counts": fold_counts,
                "subset_metrics": agg_subsets,
            }
            if is_xgb and effective_xgb_params is not None:
                entry["effective_hyperparameters"] = effective_xgb_params
            model_records.append(entry)

            if verbose:
                pos_sub = agg_subsets["positive_adr_val"]
                zero_sub = agg_subsets["zero_adr_val"]
                z_rmse = (
                    f"{zero_sub['rmse_mean']:.2f}"
                    if zero_sub["rmse_mean"] is not None
                    else "N/A"
                )
                print(
                    f"  Done {label}: all RMSE={all_agg['rmse_mean']:.4f}, "
                    f"ADR>0 RMSE={pos_sub['rmse_mean']:.4f}, "
                    f"ADR=0 RMSE={z_rmse}, total={total_s:.2f}s",
                    flush=True,
                )

    return pd.DataFrame(summary_rows), pd.DataFrame(subset_rows), model_records


def _compute_condition_deltas(model_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute (positive_adr_train - all_train) deltas per model and evaluation subset."""
    by_pair = {(r["base_model"], r["train_condition"]): r for r in model_records}
    deltas: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        all_rec = by_pair.get((model_name, "all_train"))
        pos_rec = by_pair.get((model_name, "positive_adr_train"))
        if not all_rec or not pos_rec:
            continue
        deltas[model_name] = {}
        for subset_name in SUBSET_NAMES:
            s_all = all_rec["subset_metrics"][subset_name]
            s_pos = pos_rec["subset_metrics"][subset_name]
            sub_delta: dict[str, Any] = {}
            for m_key in ("rmse", "mse", "mae", "r2"):
                v_all = s_all.get(f"{m_key}_mean")
                v_pos = s_pos.get(f"{m_key}_mean")
                sub_delta[f"delta_{m_key}"] = (
                    None if (v_all is None or v_pos is None) else float(v_pos - v_all)
                )
            deltas[model_name][subset_name] = sub_delta
    return deltas


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _fmt_mean_std(mean_val: float | None, std_val: float | None, decimals: int = 4) -> str:
    if mean_val is None or std_val is None:
        return "undefined"
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"


def _fmt_delta(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.{decimals}f}"


def format_exp_0007_markdown(
    model_records: list[dict[str, Any]],
    condition_deltas: dict[str, dict[str, Any]],
    fold_verification: dict[str, Any],
    *,
    n_train: int,
    n_train_zero_adr: int,
    n_test: int,
    seed: int,
) -> str:
    """Format EXP-0007 ADR-zero sensitivity results across all subsets."""
    by_pair = {(r["base_model"], r["train_condition"]): r for r in model_records}
    digest = fold_verification["fold_assignment_digest"]
    lines = [
        "# EXP-0007 — ADR-Zero Sensitivity Analysis (5-Fold `GroupKFold`)",
        "",
        f"- **Target:** `{TARGET}` (original ADR units; MSE in squared ADR units)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, "
        f"`train ADR==0={n_train_zero_adr}`, `test={n_test}` untouched, seed=`{seed}`)",
        "- **Validation protocol:** Same 5-fold `GroupKFold(n_splits=5, shuffle=True, "
        f"random_state={seed})` from EXP-0006 (digest `{digest}`, zero group overlap)",
        "- **Filtering rule:** Under `positive_adr_train`, `ADR == 0` rows are removed **only "
        "from each fold's training set**. All validation folds remain 100% complete and identical "
        "across both training conditions.",
        "- **Metric note:** Fold-level MSE is computed independently per fold and then averaged "
        "(never by squaring mean RMSE). On the `ADR == 0` subset, `R²` is mathematically undefined "
        "because total target variance (`SS_tot`) is zero.",
        "",
    ]

    subset_titles = {
        "all_val": "All Validation Bookings (`all_val`)",
        "positive_adr_val": "Positive-ADR Validation Bookings (`ADR > 0`)",
        "zero_adr_val": "Zero-ADR Validation Bookings (`ADR == 0`)",
    }

    for subset_name in SUBSET_NAMES:
        lines.extend(
            [
                f"## {subset_titles[subset_name]}",
                "",
                "| Model | Train Condition | RMSE (mean ± std) | MSE (mean ± std) | "
                "MAE (mean ± std) | R² (mean ± std) |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for model_name in MODEL_ORDER:
            for cond_key, _ in TRAIN_CONDITIONS:
                rec = by_pair.get((model_name, cond_key))
                if not rec:
                    continue
                sub = rec["subset_metrics"][subset_name]
                lines.append(
                    f"| {model_name} | `{cond_key}` | "
                    f"{_fmt_mean_std(sub['rmse_mean'], sub['rmse_std'])} | "
                    f"{_fmt_mean_std(sub['mse_mean'], sub['mse_std'], 2)} | "
                    f"{_fmt_mean_std(sub['mae_mean'], sub['mae_std'])} | "
                    f"{_fmt_mean_std(sub['r2_mean'], sub['r2_std'])} |"
                )

        lines.extend(
            [
                "",
                f"**Delta (`positive_adr_train` − `all_train`) on `{subset_name}`:**",
            ]
        )
        for model_name in MODEL_ORDER:
            d = condition_deltas.get(model_name, {}).get(subset_name)
            if not d:
                continue
            lines.append(
                f"- **{model_name}:** ΔRMSE `{_fmt_delta(d['delta_rmse'])}`, "
                f"ΔMSE `{_fmt_delta(d['delta_mse'], 2)}`, "
                f"ΔMAE `{_fmt_delta(d['delta_mae'])}`, "
                f"ΔR² `{_fmt_delta(d['delta_r2'])}`"
            )
        lines.append("")

    lines.extend(
        [
            "## Runtime Summary",
            "",
            "| Model | Train Condition | Mean Fold Fit (s) | Total CV Time (s) |",
            "|---|---|---:|---:|",
        ]
    )
    for rec in model_records:
        lines.append(
            f"| {rec['base_model']} | `{rec['train_condition']}` | "
            f"{rec['fit_time_mean_s']:.2f} | {rec['total_cv_time_s']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _build_reasoning(
    model_records: list[dict[str, Any]],
    condition_deltas: dict[str, dict[str, Any]],
) -> str:
    parts: list[str] = []
    for model_name in MODEL_ORDER:
        d = condition_deltas.get(model_name)
        if not d:
            continue
        d_all = d["all_val"]["delta_rmse"]
        d_pos = d["positive_adr_val"]["delta_rmse"]
        d_zero = d["zero_adr_val"]["delta_rmse"]
        z_txt = f"{d_zero:+.4f}" if d_zero is not None else "N/A"
        parts.append(
            f"{model_name} (positive_adr_train - all_train): "
            f"all_val ΔRMSE={d_all:+.4f}, ADR>0 ΔRMSE={d_pos:+.4f}, ADR=0 ΔRMSE={z_txt}"
        )
    return (
        "5-fold GroupKFold ADR-zero sensitivity analysis completed on identical complete "
        "validation folds: "
        + "; ".join(parts)
        + ". Marked 'completed' pending human review; held-out test set untouched."
    )


def run_exp_0007(
    *,
    data_path: Path = CLEANED_PATH,
    split_path: Path | None = None,
    output_dir: Path = DEFAULT_EXP_OUTPUT_DIR,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
    experiment_id: str = EXPERIMENT_ID,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int | None = None,
    estimators: dict[str, Any] | None = None,
    register_in_journal: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute EXP-0007, save isolated outputs, and optionally register in the journal."""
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
    X_train = X.iloc[train_indices].copy().reset_index(drop=True)
    y_train = y.iloc[train_indices].copy().reset_index(drop=True)
    n_train_zero_adr = int((y_train.to_numpy(dtype=float) == 0.0).sum())

    folds, _group_ids, fold_verification = build_and_verify_grouped_folds(
        X_train,
        n_splits=cv_folds,
        seed=resolved_seed,
    )

    summary_df, subset_df, model_records = evaluate_adr_zero_sensitivity(
        X_train,
        y_train,
        folds=folds,
        fold_digest=fold_verification["fold_assignment_digest"],
        seed=resolved_seed,
        estimators=estimators,
        verbose=verbose,
    )

    condition_deltas = _compute_condition_deltas(model_records)

    csv_path = output_dir / EXP_CSV_FILENAME
    subset_csv_path = output_dir / EXP_SUBSET_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    summary_df.to_csv(csv_path, index=False)
    subset_df.to_csv(subset_csv_path, index=False)
    markdown = format_exp_0007_markdown(
        model_records,
        condition_deltas,
        fold_verification,
        n_train=split_info["n_train"],
        n_train_zero_adr=n_train_zero_adr,
        n_test=split_info["n_test"],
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
        "stage": "data_cleaning",
        "status": "completed",
        "hypothesis": (
            "Excluding ADR == 0 rows from training folds only may reduce error on positive-ADR "
            "bookings, while degrading accuracy on zero-ADR bookings and revealing whether the "
            "net trade-off improves or worsens overall validation RMSE/MAE/MSE/R²."
        ),
        "changes": [
            "Compared training on all fold training rows (all_train) vs. excluding ADR == 0 rows "
            "strictly from each fold's training partition (positive_adr_train).",
            "Evaluated both conditions on identical complete 5-fold GroupKFold validation folds "
            "(all_val, positive_adr_val, zero_adr_val) for XGBRegressor and RandomForestRegressor "
            "using V1 + Derived (TotalNights, TotalGuests).",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units; MSE in squared ADR units).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 rows; source dataset unmodified).",
            f"Split: Locked 80/20 split (train={split_info['n_train']}, "
            f"train ADR==0={n_train_zero_adr}, test={split_info['n_test']} untouched, seed=42).",
            "Validation: Identical 5-fold GroupKFold(n_splits=5, shuffle=True, random_state=42) "
            "from EXP-0006 grouped by exact 19 V1 features (excluding ADR and derived features).",
            "All preprocessing fitted strictly inside each fold's training partition; no tuning.",
        ],
        "preprocessing_settings": {
            "version": "v1_plus_derived_totals",
            "v1_module": "models/shared/preprocessing/regression.py",
            "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py",
            "defaults": {"scale_numeric": False, "min_frequency": 10},
            "derived_features": ["TotalNights", "TotalGuests"],
            "adr_zero_handling": {
                "all_train": "retain all ADR == 0 rows in training and validation folds",
                "positive_adr_train": (
                    "exclude ADR == 0 rows from training fold only; validation fold untouched"
                ),
                "source_dataset_modified": False,
                "zero_adr_r2_limitation": (
                    "R² is mathematically undefined (SS_tot == 0) on the ADR == 0 validation "
                    "subset and is recorded as null rather than a misleading finite number."
                ),
            },
            "n_input_features": len(FEATURES),
            "features": list(FEATURES),
        },
        "split_metadata": {
            "created_at": split_info.get("created_at"),
            "n_rows": split_info["n_rows"],
            "n_train": split_info["n_train"],
            "n_train_zero_adr": n_train_zero_adr,
            "n_test": split_info["n_test"],
            "test_size": split_info["test_size"],
            "random_state": split_info["random_state"],
            "stratify": split_info["stratify"],
        },
        "cv_protocol": {
            "splitter": "GroupKFold",
            "n_splits": cv_folds,
            "shuffle": True,
            "random_state": resolved_seed,
            "preprocessing_fitted_inside_fold": True,
            "hyperparameter_tuning": False,
            "test_set_evaluated": False,
            "fold_verification": fold_verification,
        },
        "condition_deltas_positive_minus_all": condition_deltas,
        "reproducibility": repro,
        "models": model_records,
        "error": None,
        "decision": "Completed; pending human review of ADR-zero trade-offs",
        "reasoning": _build_reasoning(model_records, condition_deltas),
        "artifacts": {
            "split_json": _to_repo_relative(resolved_split_path),
            "results_csv": _to_repo_relative(csv_path),
            "subset_metrics_csv": _to_repo_relative(subset_csv_path),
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
        "summary_df": summary_df,
        "subset_df": subset_df,
        "condition_deltas": condition_deltas,
        "output_paths": {
            "results_csv": csv_path,
            "subset_metrics_csv": subset_csv_path,
            "results_json": json_path,
            "comparison_md": md_path,
        },
        "journal_paths": journal_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EXP-0007 (ADR-zero sensitivity analysis under 5-fold GroupKFold)."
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

    result = run_exp_0007(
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
