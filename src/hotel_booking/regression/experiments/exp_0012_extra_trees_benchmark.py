"""EXP-0012: ExtraTreesRegressor benchmark under 5-fold GroupKFold.

Evaluates an untuned ``sklearn.ensemble.ExtraTreesRegressor`` baseline on the
locked 42,440-row training partition using the exact EXP-0006 5-fold
``GroupKFold(n_splits=5, shuffle=True, random_state=42)`` splits (fold digest
``939b68677866cd41``) and the established 24 logical features (19 approved V1
features + ``TotalNights`` + ``TotalGuests`` + ``ArrivalDateWeekNumber`` +
``ArrivalDateDayOfMonth`` + ``ArrivalDayOfWeek``).

Reuses EXP-0009's exact Random Forest preprocessing pipeline (fold-local
numeric median imputation, sparse one-hot encoding with ``min_frequency=10``
on ``Country``/``Agent``, and safe unknown-category handling), and compares
Extra Trees against already-recorded EXP-0010 baselines (``RandomForestRegressor``,
``CatBoostRegressor``, and ``XGBRegressor``) without re-fitting those models or
accessing the held-out test set.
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
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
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
    default_seed,
    get_or_create_split,
)
from hotel_booking.regression.experiments.exp_0003_xgboost_baseline import (  # noqa: E402
    _json_safe_params,
)
from hotel_booking.regression.experiments.exp_0006_grouped_cv import (  # noqa: E402
    build_and_verify_grouped_folds,
)
from hotel_booking.regression.experiments.exp_0007_adr_zero_sensitivity import (  # noqa: E402
    _aggregate_subset_folds,
    compute_subset_metrics,
)
from hotel_booking.regression.experiments.exp_0009_calendar_features import (  # noqa: E402
    build_exp_0009_preprocessor,
    prepare_exp_0009_inputs,
)
from hotel_booking.regression.experiments.exp_0010_model_comparison import (  # noqa: E402
    EXPECTED_FOLD_DIGEST,
    FEATURE_SET_TAG,
    TABULAR_ALL_COLUMNS,
    TABULAR_CATEGORICAL_COLUMNS,
    TABULAR_NUMERIC_COLUMNS,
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
)

EXPERIMENT_ID = "EXP-0012"
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0012"
EXP_CSV_FILENAME = "exp_0012_cv_results.csv"
EXP_JSON_FILENAME = "exp_0012_cv_results.json"
EXP_MD_FILENAME = "exp_0012_comparison.md"

MODEL_BASE_NAME = "ExtraTreesRegressor"
MODEL_LABEL = f"{MODEL_BASE_NAME} ({FEATURE_SET_TAG})"
HISTORICAL_BASELINES_ORDER: tuple[str, ...] = (
    "RandomForestRegressor",
    "CatBoostRegressor",
    "XGBRegressor",
)


def build_extra_trees_baseline(seed: int = 42) -> ExtraTreesRegressor:
    """Return the untuned ExtraTreesRegressor baseline matching RF conventions.

    Explicitly sets ``random_state=seed`` and ``n_jobs=-1`` while preserving
    scikit-learn library defaults (``n_estimators=100``, ``criterion='squared_error'``,
    ``max_depth=None``, ``min_samples_split=2``, ``min_samples_leaf=1``,
    ``max_features=1.0``, ``bootstrap=False``).
    """
    return ExtraTreesRegressor(random_state=seed, n_jobs=-1)


def evaluate_extra_trees(
    X_cal_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fold_digest: str,
    seed: int = 42,
    estimator: ExtraTreesRegressor | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate ExtraTreesRegressor across verified 5-fold GroupKFold splits."""
    if not X_cal_train.index.equals(y_train.index):
        raise ValueError("Training features and target do not share identical row indices.")

    y_arr = y_train.to_numpy(dtype=float)
    model = estimator if estimator is not None else build_extra_trees_baseline(seed=seed)
    base_pipeline = Pipeline(
        [
            ("preprocessor", build_exp_0009_preprocessor()),
            ("model", model),
        ]
    )

    if verbose:
        print(f"Running {len(folds)}-fold GroupKFold: {MODEL_LABEL} ...", flush=True)

    fold_metrics: list[dict[str, Any]] = []
    fold_fit_times: list[float] = []
    fold_predict_times: list[float] = []
    fold_eval_times: list[float] = []

    t_all0 = time.perf_counter()
    for fold_num, (tr_idx, val_idx) in enumerate(folds, start=1):
        fold_pipe = clone(base_pipeline)
        t_fit0 = time.perf_counter()
        fold_pipe.fit(X_cal_train.iloc[tr_idx], y_train.iloc[tr_idx])
        fit_s = time.perf_counter() - t_fit0
        fold_fit_times.append(float(fit_s))

        t_pred0 = time.perf_counter()
        y_pred = np.asarray(fold_pipe.predict(X_cal_train.iloc[val_idx]), dtype=float)
        pred_s = time.perf_counter() - t_pred0
        fold_predict_times.append(float(pred_s))
        fold_eval_times.append(float(fit_s + pred_s))

        if not np.isfinite(y_pred).all():
            raise ValueError(f"{MODEL_LABEL} produced non-finite validation predictions.")
        fm = compute_subset_metrics(y_arr[val_idx], y_pred)
        fold_metrics.append(fm)

        if verbose:
            print(
                f"    fold {fold_num}/{len(folds)}: "
                f"RMSE={fm['rmse']:.4f}, MSE={fm['mse']:.2f}, "
                f"MAE={fm['mae']:.4f}, R²={fm['r2']:.4f}, "
                f"fit={fit_s:.1f}s, pred={pred_s:.2f}s",
                flush=True,
            )
    total_s = time.perf_counter() - t_all0

    agg = _aggregate_subset_folds(fold_metrics)
    summary_row = {
        "model": MODEL_LABEL,
        "base_model": MODEL_BASE_NAME,
        "feature_set": FEATURE_SET_TAG,
        "cv_rmse_mean": agg["rmse_mean"],
        "cv_rmse_std": agg["rmse_std"],
        "cv_mse_mean": agg["mse_mean"],
        "cv_mse_std": agg["mse_std"],
        "cv_mae_mean": agg["mae_mean"],
        "cv_mae_std": agg["mae_std"],
        "cv_r2_mean": agg["r2_mean"],
        "cv_r2_std": agg["r2_std"],
        "fit_time_mean_s": float(np.mean(fold_fit_times)),
        "predict_time_mean_s": float(np.mean(fold_predict_times)),
        "eval_time_mean_s": float(np.mean(fold_eval_times)),
        "total_cv_time_s": float(total_s),
    }

    model_record: dict[str, Any] = {
        **summary_row,
        "estimator_class": type(model).__name__,
        "estimator_params": _json_safe_params(model.get_params()),
        "explicit_params": {
            "random_state": model.get_params().get("random_state"),
            "n_jobs": model.get_params().get("n_jobs"),
        },
        "categorical_handling": (
            "EXP-0009 sparse OneHotEncoder (min_frequency=10 on Country/Agent; "
            "handle_unknown='ignore' on other 9 categoricals) matching RandomForestRegressor"
        ),
        "fold_assignment_digest": fold_digest,
        "fit_time_definition": (
            "per-fold Pipeline.fit wall-clock seconds including in-fold preprocessing"
        ),
        "predict_time_definition": (
            "per-fold Pipeline.predict wall-clock seconds including validation transform"
        ),
        "fold_rmse": agg["fold_rmse"],
        "fold_mse": agg["fold_mse"],
        "fold_mae": agg["fold_mae"],
        "fold_r2": agg["fold_r2"],
        "fold_fit_time_s": fold_fit_times,
        "fold_predict_time_s": fold_predict_times,
        "fold_eval_time_s": fold_eval_times,
    }

    if verbose:
        print(
            f"  Done {MODEL_LABEL}: RMSE={agg['rmse_mean']:.4f} ± {agg['rmse_std']:.4f}, "
            f"MSE={agg['mse_mean']:.2f}, MAE={agg['mae_mean']:.4f}, "
            f"R²={agg['r2_mean']:.4f}, total={total_s:.2f}s",
            flush=True,
        )

    return pd.DataFrame([summary_row]), model_record


def _pct_delta(new_val: float, ref_val: float) -> float:
    if ref_val == 0.0:
        return 0.0
    return ((new_val - ref_val) / abs(ref_val)) * 100.0


def load_historical_exp_0010_comparisons(
    et_record: dict[str, Any],
    journal_dir: Path,
) -> dict[str, Any]:
    """Compare ExtraTrees against already-recorded EXP-0010 baselines (read-only).

    Explicitly marks all EXP-0010 baselines as historical comparisons (not
    re-fitted during EXP-0012). Verifies identical fold digest before computing
    fold-by-fold deltas.
    """
    exp10_path = Path(journal_dir) / EXPERIMENTS_SUBDIR / "EXP-0010.json"
    if not exp10_path.is_file():
        return {"source_experiment": None, "baselines": {}, "deltas_et_minus_baseline": {}}

    data10 = json.loads(exp10_path.read_text(encoding="utf-8"))
    ref_digest = (
        data10.get("cv_protocol", {})
        .get("fold_verification", {})
        .get("fold_assignment_digest")
    )
    same_folds = ref_digest == et_record.get("fold_assignment_digest")
    by_base10 = {m["base_model"]: m for m in data10.get("models", [])}

    baselines: dict[str, dict[str, Any]] = {}
    deltas: dict[str, dict[str, Any]] = {}
    for base_name in HISTORICAL_BASELINES_ORDER:
        ref = by_base10.get(base_name)
        if ref is None:
            continue
        baselines[base_name] = {
            "source": "EXP-0010 (historical recorded baseline; not re-fitted in EXP-0012)",
            "model": ref["model"],
            "fold_assignment_digest": ref.get("fold_assignment_digest"),
            "cv_rmse_mean": float(ref["cv_rmse_mean"]),
            "cv_rmse_std": float(ref["cv_rmse_std"]),
            "cv_mse_mean": float(ref["cv_mse_mean"]),
            "cv_mse_std": float(ref["cv_mse_std"]),
            "cv_mae_mean": float(ref["cv_mae_mean"]),
            "cv_mae_std": float(ref["cv_mae_std"]),
            "cv_r2_mean": float(ref["cv_r2_mean"]),
            "cv_r2_std": float(ref["cv_r2_std"]),
            "fit_time_mean_s": float(ref["fit_time_mean_s"]),
            "total_cv_time_s": float(ref["total_cv_time_s"]),
            "fold_rmse": [float(v) for v in ref["fold_rmse"]],
            "fold_mae": [float(v) for v in ref["fold_mae"]],
        }
        entry: dict[str, Any] = {
            "delta_rmse": float(et_record["cv_rmse_mean"] - ref["cv_rmse_mean"]),
            "pct_delta_rmse": float(
                _pct_delta(et_record["cv_rmse_mean"], ref["cv_rmse_mean"])
            ),
            "delta_mse": float(et_record["cv_mse_mean"] - ref["cv_mse_mean"]),
            "pct_delta_mse": float(
                _pct_delta(et_record["cv_mse_mean"], ref["cv_mse_mean"])
            ),
            "delta_mae": float(et_record["cv_mae_mean"] - ref["cv_mae_mean"]),
            "pct_delta_mae": float(
                _pct_delta(et_record["cv_mae_mean"], ref["cv_mae_mean"])
            ),
            "delta_r2": float(et_record["cv_r2_mean"] - ref["cv_r2_mean"]),
            "same_fold_digest_verified": bool(same_folds),
        }
        if same_folds and len(et_record["fold_rmse"]) == len(ref["fold_rmse"]):
            fold_rmse_d = [
                float(ev - rv)
                for ev, rv in zip(et_record["fold_rmse"], ref["fold_rmse"], strict=True)
            ]
            fold_mae_d = [
                float(ev - rv)
                for ev, rv in zip(et_record["fold_mae"], ref["fold_mae"], strict=True)
            ]
            entry.update(
                {
                    "fold_rmse_deltas": fold_rmse_d,
                    "n_folds_et_better_rmse": int(sum(1 for d in fold_rmse_d if d < 0.0)),
                    "fold_mae_deltas": fold_mae_d,
                    "n_folds_et_better_mae": int(sum(1 for d in fold_mae_d if d < 0.0)),
                    "n_folds_total": len(fold_rmse_d),
                }
            )
        deltas[base_name] = entry

    return {
        "source_experiment": "EXP-0010",
        "source_snapshot": "docs/regression_journal/experiments/EXP-0010.json",
        "historical_baselines_re_fitted": False,
        "same_fold_digest_verified": bool(same_folds),
        "baselines": baselines,
        "deltas_et_minus_baseline": deltas,
    }


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0012_markdown(
    et_record: dict[str, Any],
    hist_comparisons: dict[str, Any],
    fold_verification: dict[str, Any],
    *,
    n_train: int,
    n_test: int,
    seed: int,
) -> str:
    """Format EXP-0012 Extra Trees benchmark and historical comparisons as Markdown."""
    digest = fold_verification["fold_assignment_digest"]
    lines = [
        "# EXP-0012 — ExtraTreesRegressor Benchmark (5-Fold `GroupKFold`)",
        "",
        f"- **Target:** `{TARGET}` (original ADR units; MSE in ADR²; `ADR == 0` rows retained)",
        "- **Feature set (24 logical features):** 19 approved V1 features + `TotalNights` + "
        "`TotalGuests` (EXP-0005) + `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, "
        "`ArrivalDayOfWeek` (EXP-0009)",
        "- **Preprocessing:** Exact EXP-0009 sparse OHE pipeline matching `RandomForestRegressor` "
        "(fold-local median imputation; `min_frequency=10` on `Country`/`Agent`; safe unknown "
        "category handling)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}` untouched, "
        f"seed=`{seed}`)",
        "- **Validation protocol:** Exact EXP-0006 5-fold `GroupKFold(n_splits=5, shuffle=True, "
        f"random_state={seed})` grouped strictly on the 19 V1 features (digest `{digest}`, "
        "zero group overlap; group keys NOT redefined)",
        "",
        "## ExtraTreesRegressor Per-Fold Results (Newly Fitted in EXP-0012)",
        "",
        "| Fold | RMSE | MSE | MAE | R² | Fit (s) | Pred (s) | Fold Eval (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i in range(len(et_record["fold_rmse"])):
        lines.append(
            f"| {i + 1} | {et_record['fold_rmse'][i]:.4f} | {et_record['fold_mse'][i]:.2f} | "
            f"{et_record['fold_mae'][i]:.4f} | {et_record['fold_r2'][i]:.4f} | "
            f"{et_record['fold_fit_time_s'][i]:.2f} | "
            f"{et_record['fold_predict_time_s'][i]:.3f} | "
            f"{et_record['fold_eval_time_s'][i]:.2f} |"
        )
    lines.append(
        f"| **Mean ± Std** | **{et_record['cv_rmse_mean']:.4f} ± {et_record['cv_rmse_std']:.4f}** "
        f"| **{et_record['cv_mse_mean']:.2f} ± {et_record['cv_mse_std']:.2f}** "
        f"| **{et_record['cv_mae_mean']:.4f} ± {et_record['cv_mae_std']:.4f}** "
        f"| **{et_record['cv_r2_mean']:.4f} ± {et_record['cv_r2_std']:.4f}** "
        f"| **{et_record['fit_time_mean_s']:.2f}** | **{et_record['predict_time_mean_s']:.3f}** "
        f"| **{et_record['total_cv_time_s']:.2f} (total)** |"
    )

    baselines = hist_comparisons.get("baselines", {})
    deltas = hist_comparisons.get("deltas_et_minus_baseline", {})
    if baselines:
        lines.extend(
            [
                "",
                "## Comparison Against Historical EXP-0010 Baselines (Same 24 Features & Folds)",
                "",
                "> Note: `RandomForestRegressor`, `CatBoostRegressor`, and `XGBRegressor` metrics "
                "below are **already-recorded historical EXP-0010 results** (not re-fitted during "
                f"EXP-0012), evaluated on the same locked 5-fold GroupKFold digest (`{digest}`).",
                "",
                "| Model | Source | RMSE (mean ± std) | MSE (mean ± std) | MAE (mean ± std) | "
                "R² (mean ± std) | Total CV (s) |",
                "|---|---|---:|---:|---:|---:|---:|",
                f"| **ExtraTreesRegressor** | EXP-0012 (fitted now) | "
                f"{et_record['cv_rmse_mean']:.4f} ± {et_record['cv_rmse_std']:.4f} | "
                f"{et_record['cv_mse_mean']:.2f} ± {et_record['cv_mse_std']:.2f} | "
                f"{et_record['cv_mae_mean']:.4f} ± {et_record['cv_mae_std']:.4f} | "
                f"{et_record['cv_r2_mean']:.4f} ± {et_record['cv_r2_std']:.4f} | "
                f"{et_record['total_cv_time_s']:.2f} |",
            ]
        )
        for name in HISTORICAL_BASELINES_ORDER:
            b = baselines.get(name)
            if not b:
                continue
            lines.append(
                f"| {name} | EXP-0010 (historical) | "
                f"{b['cv_rmse_mean']:.4f} ± {b['cv_rmse_std']:.4f} | "
                f"{b['cv_mse_mean']:.2f} ± {b['cv_mse_std']:.2f} | "
                f"{b['cv_mae_mean']:.4f} ± {b['cv_mae_std']:.4f} | "
                f"{b['cv_r2_mean']:.4f} ± {b['cv_r2_std']:.4f} | "
                f"{b['total_cv_time_s']:.2f} |"
            )

        lines.extend(["", "### Delta (`ExtraTreesRegressor` − Historical EXP-0010 Baseline)", ""])
        for name in HISTORICAL_BASELINES_ORDER:
            d = deltas.get(name)
            if not d:
                continue
            fold_note = ""
            if "fold_rmse_deltas" in d:
                f_str = ", ".join(f"{v:+.4f}" for v in d["fold_rmse_deltas"])
                fold_note = (
                    f" | RMSE folds better: `{d['n_folds_et_better_rmse']}/{d['n_folds_total']}` "
                    f"(`[{f_str}]`), "
                    f"MAE folds better: `{d['n_folds_et_better_mae']}/{d['n_folds_total']}`"
                )
            lines.append(
                f"- **vs. {name}:** "
                f"ΔRMSE `{d['delta_rmse']:+.4f}` (`{d['pct_delta_rmse']:+.2f}%`), "
                f"ΔMSE `{d['delta_mse']:+.2f}` (`{d['pct_delta_mse']:+.2f}%`), "
                f"ΔMAE `{d['delta_mae']:+.4f}` (`{d['pct_delta_mae']:+.2f}%`), "
                f"ΔR² `{d['delta_r2']:+.4f}`{fold_note}"
            )

    lines.append("")
    return "\n".join(lines)


def _build_reasoning(et_record: dict[str, Any], hist_comparisons: dict[str, Any]) -> str:
    deltas = hist_comparisons.get("deltas_et_minus_baseline", {})
    parts = [
        f"ExtraTreesRegressor: RMSE={et_record['cv_rmse_mean']:.4f}±"
        f"{et_record['cv_rmse_std']:.4f}, MSE={et_record['cv_mse_mean']:.2f}, "
        f"MAE={et_record['cv_mae_mean']:.4f}, R²={et_record['cv_r2_mean']:.4f}, "
        f"total={et_record['total_cv_time_s']:.2f}s"
    ]
    for name in HISTORICAL_BASELINES_ORDER:
        d = deltas.get(name)
        if d:
            parts.append(
                f"vs historical EXP-0010 {name}: ΔRMSE={d['delta_rmse']:+.4f} "
                f"({d['pct_delta_rmse']:+.2f}%), ΔMAE={d['delta_mae']:+.4f} "
                f"({d['pct_delta_mae']:+.2f}%)"
            )
    return (
        f"5-fold GroupKFold ExtraTreesRegressor benchmark completed on V1+Derived+Calendar "
        f"(fold digest {et_record['fold_assignment_digest']}): "
        + "; ".join(parts)
        + ". Marked 'completed' pending human review; held-out test set untouched."
    )


def run_exp_0012(
    *,
    data_path: Path = CLEANED_PATH,
    split_path: Path | None = None,
    output_dir: Path = DEFAULT_EXP_OUTPUT_DIR,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
    experiment_id: str = EXPERIMENT_ID,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    seed: int | None = None,
    estimator: ExtraTreesRegressor | None = None,
    expected_fold_digest: str | None = EXPECTED_FOLD_DIGEST,
    register_in_journal: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute EXP-0012, save isolated outputs, and optionally register in the journal."""
    resolved_seed = default_seed() if seed is None else int(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_split_path = split_path or (DEFAULT_RESULTS_DIR / DEFAULT_SPLIT_FILENAME)

    df = pd.read_csv(data_path)
    X_v1, X_with_date, y = prepare_exp_0009_inputs(df)

    split_info = get_or_create_split(
        y,
        resolved_split_path,
        test_size=test_size,
        seed=resolved_seed,
        dataset_path=Path(data_path),
    )

    # Slice training rows only; held-out test rows are never accessed or evaluated.
    train_indices = split_info["train_indices"]
    X_v1_train = X_v1.iloc[train_indices].copy().reset_index(drop=True)
    X_cal_train = X_with_date.iloc[train_indices].copy().reset_index(drop=True)
    y_train = y.iloc[train_indices].copy().reset_index(drop=True)

    # Group strictly by the 19 approved V1 features (exact EXP-0006 folds).
    folds, _group_ids, fold_verification = build_and_verify_grouped_folds(
        X_v1_train,
        n_splits=cv_folds,
        seed=resolved_seed,
    )
    actual_digest = fold_verification["fold_assignment_digest"]
    if expected_fold_digest is not None and actual_digest != expected_fold_digest:
        raise ValueError(
            f"GroupKFold digest mismatch: expected '{expected_fold_digest}', got '{actual_digest}'."
        )

    summary_df, et_record = evaluate_extra_trees(
        X_cal_train,
        y_train,
        folds=folds,
        fold_digest=actual_digest,
        seed=resolved_seed,
        estimator=estimator,
        verbose=verbose,
    )

    hist_comparisons = load_historical_exp_0010_comparisons(et_record, Path(journal_dir))

    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    summary_df.to_csv(csv_path, index=False)
    markdown = format_exp_0012_markdown(
        et_record,
        hist_comparisons,
        fold_verification,
        n_train=split_info["n_train"],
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

    record = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "recorded_at": timestamp,
        "provenance": "recorded_automatically",
        "stage": "model_comparison",
        "status": "completed",
        "hypothesis": (
            "ExtraTreesRegressor with randomized split thresholds may train faster than "
            "RandomForestRegressor on the 24-feature sparse OHE representation while reducing "
            "variance or matching RF's strong MAE/RMSE trade-off under 5-fold GroupKFold CV."
        ),
        "changes": [
            "Benchmarked untuned sklearn.ensemble.ExtraTreesRegressor(random_state=42, n_jobs=-1) "
            "using EXP-0009's exact sparse OHE preprocessing pipeline (24 logical features).",
            "Compared results against historical EXP-0010 baselines (RandomForestRegressor, "
            "CatBoostRegressor, XGBRegressor) without re-fitting those models.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units; MSE in ADR²; ADR == 0 rows retained; "
            "no target log transform).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 rows; unmodified).",
            f"Split: Locked 80/20 split (train={split_info['n_train']}, "
            f"test={split_info['n_test']} untouched, seed={resolved_seed}).",
            "Validation: Exact EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, "
            f"random_state={resolved_seed}) grouped strictly by the 19 V1 features "
            f"(digest={actual_digest}; groups not redefined).",
            "Shared models/shared/preprocessing/regression.py unmodified; "
            "no hyperparameter tuning, no pipeline integration, no ensembling.",
        ],
        "preprocessing_settings": {
            "version": "v1_plus_derived_totals_plus_calendar",
            "logical_feature_count": len(TABULAR_ALL_COLUMNS),
            "numeric_features": list(TABULAR_NUMERIC_COLUMNS),
            "categorical_features": list(TABULAR_CATEGORICAL_COLUMNS),
            "v1_module": "models/shared/preprocessing/regression.py",
            "derived_module": (
                "src/hotel_booking/regression/experiments/exp_0005_derived_features.py"
            ),
            "calendar_module": (
                "src/hotel_booking/regression/experiments/exp_0009_calendar_features.py"
            ),
            "benchmark_module": (
                "src/hotel_booking/regression/experiments/exp_0012_extra_trees_benchmark.py"
            ),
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
            "splitter": "GroupKFold",
            "n_splits": cv_folds,
            "shuffle": True,
            "random_state": resolved_seed,
            "preprocessing_fitted_inside_fold": True,
            "hyperparameter_tuning": False,
            "test_set_evaluated": False,
            "fold_verification": fold_verification,
        },
        "historical_baseline_comparisons": hist_comparisons,
        "reproducibility": repro,
        "models": [et_record],
        "error": None,
        "decision": "Completed; pending human review before retaining or discarding ExtraTrees",
        "reasoning": _build_reasoning(et_record, hist_comparisons),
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
        "summary_df": summary_df,
        "historical_comparisons": hist_comparisons,
        "output_paths": {
            "results_csv": csv_path,
            "results_json": json_path,
            "comparison_md": md_path,
        },
        "journal_paths": journal_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EXP-0012 (ExtraTreesRegressor benchmark under 5-fold GroupKFold)."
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

    result = run_exp_0012(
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
