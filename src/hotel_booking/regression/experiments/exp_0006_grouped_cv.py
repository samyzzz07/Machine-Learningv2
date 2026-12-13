"""EXP-0006: Grouped Cross-Validation for exact duplicate-feature profiles.

Evaluates five model configurations on the locked 42,440 training rows using
5-fold ``GroupKFold(n_splits=5, shuffle=True, random_state=42)`` grouped by
exact 19-feature V1 booking-time profiles (excluding ADR). Compares grouped CV
estimates against already-saved ordinary KFold results from EXP-0001/EXP-0005
without modifying any prior artifacts or evaluating the held-out test set.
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
import xgboost
from sklearn.model_selection import GroupKFold, cross_validate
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
from hotel_booking.regression.experiments.experiment_journal import (  # noqa: E402
    DEFAULT_JOURNAL_DIR,
    EXPERIMENTS_SUBDIR,
    capture_reproducibility_context,
    register_experiment,
)
from models.shared.preprocessing.regression import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CLEANED_PATH,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
    get_xy,
    prepare_features,
)

EXPERIMENT_ID = "EXP-0006"
DEFAULT_EXP_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "exp_0006"
EXP_CSV_FILENAME = "exp_0006_cv_results.csv"
EXP_JSON_FILENAME = "exp_0006_cv_results.json"
EXP_MD_FILENAME = "exp_0006_comparison.md"

CONFIG_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("XGBRegressor (V1)", "XGBRegressor", False),
    ("XGBRegressor (V1 + Derived)", "XGBRegressor", True),
    ("RandomForestRegressor (V1)", "RandomForestRegressor", False),
    ("RandomForestRegressor (V1 + Derived)", "RandomForestRegressor", True),
    ("Ridge (V1)", "Ridge", False),
)


def _canonical_profile_tuples(X: pd.DataFrame) -> list[tuple[Any, ...]]:
    """Build exact, collision-free canonical tuples over the 19 approved V1 features."""
    if TARGET in X.columns:
        raise ValueError(f"Target '{TARGET}' must not be included in feature group keys.")
    prepared = prepare_features(X)
    numeric_set = set(NUMERIC_FEATURES)
    cat_set = set(CATEGORICAL_FEATURES)

    col_values: list[list[Any]] = []
    for col in FEATURES:
        series = prepared[col]
        if col in numeric_set:
            vals = []
            for v in series.to_list():
                if pd.isna(v):
                    vals.append(None)
                else:
                    fval = float(v)
                    vals.append(0.0 if fval == 0.0 else fval)
            col_values.append(vals)
        elif col in cat_set:
            col_values.append([None if pd.isna(v) else str(v) for v in series.to_list()])
        else:  # pragma: no cover - defensive guard if FEATURES diverges
            raise ValueError(f"Feature '{col}' not classified as numeric or categorical.")

    return list(zip(*col_values, strict=True))


def _sort_key_for_profile(profile: tuple[Any, ...]) -> tuple[tuple[bool, Any], ...]:
    return tuple((val is None, "" if val is None else val) for val in profile)


def compute_v1_feature_group_ids(X: pd.DataFrame) -> np.ndarray:
    """Assign collision-free, deterministic integer group IDs from the 19 V1 features.

    Uses exact canonical tuple equality over V1 ``prepare_features(X)`` (never
    including ``ADR`` and unaffected by deterministic derived features).
    """
    profiles = _canonical_profile_tuples(X)
    unique_profiles = sorted(set(profiles), key=_sort_key_for_profile)
    profile_to_id = {prof: idx for idx, prof in enumerate(unique_profiles)}
    group_ids = np.array([profile_to_id[prof] for prof in profiles], dtype=np.int64)

    # Pre-fit invariant: identical profiles share one ID, distinct profiles never collide.
    if len(set(group_ids.tolist())) != len(unique_profiles):
        raise ValueError("Group ID cardinality mismatch against canonical V1 profiles.")
    seen: dict[int, tuple[Any, ...]] = {}
    for gid, prof in zip(group_ids.tolist(), profiles, strict=True):
        prev = seen.get(gid)
        if prev is None:
            seen[gid] = prof
        elif prev != prof:
            raise ValueError(f"Group ID collision detected for group {gid}.")
    return group_ids


def _indices_digest(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()[:16]


def build_and_verify_grouped_folds(
    X_train: pd.DataFrame,
    *,
    n_splits: int = DEFAULT_CV_FOLDS,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, dict[str, Any]]:
    """Construct GroupKFold splits on exact V1 profiles and verify all fold invariants."""
    group_ids = compute_v1_feature_group_ids(X_train)
    n_rows = len(X_train)
    n_unique_groups = int(len(np.unique(group_ids)))
    if n_unique_groups < n_splits:
        raise ValueError(
            f"Cannot form {n_splits} grouped folds with only {n_unique_groups} unique groups."
        )

    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    fold_summaries: list[dict[str, Any]] = []
    all_val_indices: list[np.ndarray] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(
        splitter.split(X_train, groups=group_ids), start=1
    ):
        tr_idx = np.asarray(tr_idx, dtype=int)
        val_idx = np.asarray(val_idx, dtype=int)

        tr_set = set(tr_idx.tolist())
        val_set = set(val_idx.tolist())
        if tr_set & val_set:
            raise ValueError(f"Fold {fold_idx} has overlapping train and validation row indices.")
        if len(tr_set) + len(val_set) != n_rows:
            raise ValueError(f"Fold {fold_idx} does not partition all {n_rows} training rows.")

        tr_groups = set(group_ids[tr_idx].tolist())
        val_groups = set(group_ids[val_idx].tolist())
        overlap = tr_groups & val_groups
        if overlap:
            raise ValueError(
                f"Fold {fold_idx} leaks {len(overlap)} group IDs across train and validation."
            )

        folds.append((tr_idx, val_idx))
        all_val_indices.append(val_idx)
        fold_summaries.append(
            {
                "fold": fold_idx,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(val_idx)),
                "n_train_groups": int(len(tr_groups)),
                "n_val_groups": int(len(val_groups)),
                "overlapping_groups": 0,
                "val_indices_sha256_prefix": _indices_digest(val_idx),
            }
        )

    combined_val = np.concatenate(all_val_indices)
    if len(combined_val) != n_rows or set(combined_val.tolist()) != set(range(n_rows)):
        raise ValueError(
            "Grouped folds do not cover every training row exactly once as validation."
        )

    counts = pd.Series(group_ids).value_counts()
    dup_groups = int((counts >= 2).sum())
    dup_rows = int(counts[counts >= 2].sum())
    verification = {
        "splitter": "GroupKFold",
        "n_splits": n_splits,
        "shuffle": True,
        "random_state": seed,
        "group_key": "exact_19_approved_v1_features_canonical_tuple",
        "target_excluded_from_group_key": True,
        "derived_features_excluded_from_group_key": True,
        "n_train_rows": n_rows,
        "n_unique_groups": n_unique_groups,
        "n_duplicate_feature_groups": dup_groups,
        "n_rows_in_duplicate_groups": dup_rows,
        "zero_group_overlap_verified": True,
        "exact_single_validation_coverage_verified": True,
        "identical_folds_shared_across_all_configs": True,
        "fold_assignment_digest": _indices_digest(combined_val),
        "folds": fold_summaries,
    }
    return folds, group_ids, verification


def _build_estimators(seed: int) -> dict[str, Any]:
    baselines = build_baseline_models(seed=seed)
    return {
        "XGBRegressor": build_xgboost_baseline(seed=seed),
        "RandomForestRegressor": baselines["RandomForestRegressor"],
        "Ridge": baselines["Ridge"],
    }


def evaluate_grouped_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fold_digest: str,
    seed: int = 42,
    estimators: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate all five model configurations on the exact same verified grouped folds."""
    model_pool = estimators if estimators is not None else _build_estimators(seed=seed)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    summary_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []

    for label, base_name, with_derived in CONFIG_SPECS:
        estimator = model_pool[base_name]
        preprocessor = build_exp_0005_preprocessor() if with_derived else build_preprocessor()
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        if verbose:
            print(f"Running 5-fold GroupKFold: {label} ...", flush=True)

        is_xgb = isinstance(estimator, XGBRegressor)
        t0 = time.perf_counter()
        cv_out = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=folds,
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
            "base_model": base_name,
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

        entry: dict[str, Any] = {
            **row,
            "estimator_class": type(estimator).__name__,
            "estimator_params": _json_safe_params(estimator.get_params()),
            "fold_assignment_digest": fold_digest,
            "fit_time_definition": (
                "per-fold Pipeline.fit wall-clock seconds including in-fold preprocessing"
            ),
            "fold_rmse": [float(v) for v in fold_rmse],
            "fold_mae": [float(v) for v in fold_mae],
            "fold_r2": [float(v) for v in fold_r2],
            "fold_fit_time_s": [float(v) for v in fold_fit_time],
        }
        if is_xgb:
            entry["effective_hyperparameters"] = _extract_effective_xgb_params(
                cv_out["estimator"][0].named_steps["model"]
            )
        model_records.append(entry)

        if verbose:
            print(
                f"  Done {label}: RMSE={row['cv_rmse_mean']:.4f} ± {row['cv_rmse_std']:.4f}, "
                f"MAE={row['cv_mae_mean']:.4f} ± {row['cv_mae_std']:.4f}, "
                f"R²={row['cv_r2_mean']:.4f}, total={elapsed_s:.2f}s",
                flush=True,
            )

    return pd.DataFrame(summary_rows), model_records


def load_saved_ordinary_kfold_references(journal_dir: Path) -> dict[str, dict[str, Any]]:
    """Read already-saved ordinary KFold metrics from EXP-0001, EXP-0003, and EXP-0005."""
    refs: dict[str, dict[str, Any]] = {}
    exp_dir = Path(journal_dir) / EXPERIMENTS_SUBDIR

    exp01 = exp_dir / "EXP-0001.json"
    if exp01.is_file():
        data01 = json.loads(exp01.read_text(encoding="utf-8"))
        for m in data01.get("models", []):
            if m["model"] == "Ridge":
                refs["Ridge (V1)"] = {**m, "source_experiment": "EXP-0001"}
            elif m["model"] == "RandomForestRegressor":
                refs["RandomForestRegressor (V1)"] = {**m, "source_experiment": "EXP-0001"}

    exp03 = exp_dir / "EXP-0003.json"
    if exp03.is_file():
        data03 = json.loads(exp03.read_text(encoding="utf-8"))
        for m in data03.get("models", []):
            if m["model"] == "XGBRegressor":
                refs["XGBRegressor (V1)"] = {**m, "source_experiment": "EXP-0003"}

    exp05 = exp_dir / "EXP-0005.json"
    if exp05.is_file():
        data05 = json.loads(exp05.read_text(encoding="utf-8"))
        for m in data05.get("models", []):
            if m["model"] in {
                "XGBRegressor (V1)",
                "XGBRegressor (V1 + Derived)",
                "RandomForestRegressor (V1)",
                "RandomForestRegressor (V1 + Derived)",
            }:
                refs[m["model"]] = {**m, "source_experiment": "EXP-0005"}

    return refs


def _to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def format_exp_0006_markdown(
    model_records: list[dict[str, Any]],
    ordinary_refs: dict[str, dict[str, Any]],
    fold_verification: dict[str, Any],
    *,
    n_train: int,
    n_test: int,
    seed: int,
) -> str:
    """Format EXP-0006 grouped CV results and protocol comparison tables."""
    lines = [
        "# EXP-0006 — Grouped 5-Fold CV by Exact 19-Feature Profile",
        "",
        f"- **Target:** `{TARGET}` (original ADR units)",
        f"- **Split:** Locked 80/20 train/test (`train={n_train}`, `test={n_test}` "
        f"untouched, seed=`{seed}`)",
        "- **Validation protocol:** `GroupKFold(n_splits=5, shuffle=True, random_state=42)` "
        "grouped by exact canonical 19-feature V1 profile (zero group overlap verified)",
        "- **Important protocol note:** Differences below compare **two validation protocols** "
        "(strict unseen-profile generalization under `GroupKFold` vs. mixed-profile `KFold`), "
        "not pure model improvements.",
        "",
        "## Grouped CV Results (`GroupKFold`, Training Split Only)",
        "",
        "| Model Configuration | GroupKFold RMSE (mean ± std) | GroupKFold MAE (mean ± std) | "
        "GroupKFold R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for rec in sorted(model_records, key=lambda r: r["cv_rmse_mean"]):
        lines.append(
            f"| {rec['model']} | "
            f"{rec['cv_rmse_mean']:.4f} ± {rec['cv_rmse_std']:.4f} | "
            f"{rec['cv_mae_mean']:.4f} ± {rec['cv_mae_std']:.4f} | "
            f"{rec['cv_r2_mean']:.4f} ± {rec['cv_r2_std']:.4f} | "
            f"{rec['fit_time_mean_s']:.2f} | {rec['total_cv_time_s']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Protocol Comparison: `GroupKFold` minus Saved Ordinary `KFold`",
            "",
            "| Model Configuration | Ref Source | KFold RMSE | GroupKFold RMSE | ΔRMSE (Grp−KF) | "
            "KFold MAE | GroupKFold MAE | ΔMAE (Grp−KF) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rec in model_records:
        ref = ordinary_refs.get(rec["model"])
        if ref:
            d_rmse = rec["cv_rmse_mean"] - ref["cv_rmse_mean"]
            d_mae = rec["cv_mae_mean"] - ref["cv_mae_mean"]
            lines.append(
                f"| {rec['model']} | {ref['source_experiment']} | "
                f"{ref['cv_rmse_mean']:.4f} | {rec['cv_rmse_mean']:.4f} | {d_rmse:+.4f} | "
                f"{ref['cv_mae_mean']:.4f} | {rec['cv_mae_mean']:.4f} | {d_mae:+.4f} |"
            )

    by_label = {r["model"]: r for r in model_records}
    lines.extend(
        [
            "",
            "## Within-`GroupKFold` Effect of `TotalNights` + `TotalGuests`",
            "",
            "| Model | GroupKFold V1 RMSE | GroupKFold V1+Derived RMSE | ΔRMSE | "
            "GroupKFold V1 MAE | GroupKFold V1+Derived MAE | ΔMAE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for base in ("XGBRegressor", "RandomForestRegressor"):
        v1 = by_label.get(f"{base} (V1)")
        der = by_label.get(f"{base} (V1 + Derived)")
        if v1 and der:
            lines.append(
                f"| {base} | {v1['cv_rmse_mean']:.4f} | {der['cv_rmse_mean']:.4f} | "
                f"{der['cv_rmse_mean'] - v1['cv_rmse_mean']:+.4f} | "
                f"{v1['cv_mae_mean']:.4f} | {der['cv_mae_mean']:.4f} | "
                f"{der['cv_mae_mean'] - v1['cv_mae_mean']:+.4f} |"
            )

    lines.extend(
        [
            "",
            "## Grouped Fold Verification",
            "",
            "| Fold | Train Rows | Val Rows | Train Groups | Val Groups | Overlapping Groups |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for f in fold_verification["folds"]:
        lines.append(
            f"| {f['fold']} | {f['n_train_rows']} | {f['n_val_rows']} | "
            f"{f['n_train_groups']} | {f['n_val_groups']} | {f['overlapping_groups']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _build_reasoning(
    model_records: list[dict[str, Any]],
    ordinary_refs: dict[str, dict[str, Any]],
) -> str:
    parts: list[str] = []
    for rec in model_records:
        ref = ordinary_refs.get(rec["model"])
        if ref:
            d_rmse = rec["cv_rmse_mean"] - ref["cv_rmse_mean"]
            d_mae = rec["cv_mae_mean"] - ref["cv_mae_mean"]
            parts.append(
                f"{rec['model']}: GroupKFold RMSE={rec['cv_rmse_mean']:.4f} "
                f"(Δ={d_rmse:+.4f} vs KFold), MAE={rec['cv_mae_mean']:.4f} (Δ={d_mae:+.4f})"
            )
        else:
            parts.append(
                f"{rec['model']}: GroupKFold RMSE={rec['cv_rmse_mean']:.4f}, "
                f"MAE={rec['cv_mae_mean']:.4f}"
            )
    return (
        "5-fold GroupKFold (zero exact 19-feature profile overlap across train/val) completed "
        "on training rows only: "
        + "; ".join(parts)
        + ". Protocol comparison reflects unseen-profile generalization vs mixed-profile KFold. "
        "Status kept 'completed' pending review; held-out test set remains untouched."
    )


def run_exp_0006(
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
    """Execute EXP-0006 grouped CV, save isolated outputs, and optionally log to journal."""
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

    folds, _group_ids, fold_verification = build_and_verify_grouped_folds(
        X_train,
        n_splits=cv_folds,
        seed=resolved_seed,
    )

    results_df, model_records = evaluate_grouped_cv(
        X_train,
        y_train,
        folds=folds,
        fold_digest=fold_verification["fold_assignment_digest"],
        seed=resolved_seed,
        estimators=estimators,
        verbose=verbose,
    )

    ordinary_refs = load_saved_ordinary_kfold_references(Path(journal_dir))
    csv_path = output_dir / EXP_CSV_FILENAME
    json_path = output_dir / EXP_JSON_FILENAME
    md_path = output_dir / EXP_MD_FILENAME

    results_df.to_csv(csv_path, index=False)
    markdown = format_exp_0006_markdown(
        model_records,
        ordinary_refs,
        fold_verification,
        n_train=split_info["n_train"],
        n_test=split_info["n_test"],
        seed=resolved_seed,
    )
    md_path.write_text(markdown, encoding="utf-8")

    protocol_deltas: dict[str, dict[str, Any]] = {}
    for rec in model_records:
        ref = ordinary_refs.get(rec["model"])
        if ref:
            protocol_deltas[rec["model"]] = {
                "ordinary_kfold_source": ref["source_experiment"],
                "ordinary_kfold_rmse_mean": float(ref["cv_rmse_mean"]),
                "grouped_kfold_rmse_mean": float(rec["cv_rmse_mean"]),
                "delta_rmse_grouped_minus_kfold": float(
                    rec["cv_rmse_mean"] - ref["cv_rmse_mean"]
                ),
                "ordinary_kfold_mae_mean": float(ref["cv_mae_mean"]),
                "grouped_kfold_mae_mean": float(rec["cv_mae_mean"]),
                "delta_mae_grouped_minus_kfold": float(
                    rec["cv_mae_mean"] - ref["cv_mae_mean"]
                ),
                "ordinary_kfold_r2_mean": float(ref["cv_r2_mean"]),
                "grouped_kfold_r2_mean": float(rec["cv_r2_mean"]),
                "delta_r2_grouped_minus_kfold": float(rec["cv_r2_mean"] - ref["cv_r2_mean"]),
            }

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
            "Grouping 5-fold CV by exact 19-feature V1 profile will reveal how much ordinary "
            "KFold RMSE/MAE relies on memorizing repeated booking profiles (especially for "
            "unpruned RandomForestRegressor) and test whether EXP-0005's TotalNights and "
            "TotalGuests gains persist on strictly unseen feature profiles."
        ),
        "changes": [
            "Replaced shuffled row-level KFold with GroupKFold(n_splits=5, shuffle=True, "
            f"random_state={resolved_seed}) grouped by exact canonical 19-feature V1 profile "
            "(excluding ADR and unaffected by derived features).",
            "Evaluated 5 configurations (XGBRegressor V1 & V1+Derived, RandomForestRegressor "
            "V1 & V1+Derived, Ridge V1) on identical pre-verified grouped folds.",
            "Compared grouped CV against already-saved ordinary KFold metrics without modifying "
            "or rerunning prior baseline experiments.",
        ],
        "fixed_conditions": [
            f"Target: {TARGET} (original ADR units).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows; no rows deleted).",
            "Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).",
            "Preprocessing: Locked V1 (models/shared/preprocessing/regression.py) and isolated "
            "EXP-0005 derived-feature pipeline fitted strictly inside each training fold.",
            "No hyperparameter tuning.",
        ],
        "preprocessing_settings": {
            "version": "v1_and_v1_plus_derived_totals",
            "v1_module": "models/shared/preprocessing/regression.py",
            "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py",
            "defaults": {"scale_numeric": False, "min_frequency": 10},
            "n_input_features": len(FEATURES),
            "features": list(FEATURES),
            "grouping_method": "collision_free_canonical_tuple_over_19_v1_features",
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
        "protocol_comparison_vs_ordinary_kfold": protocol_deltas,
        "reproducibility": repro,
        "models": model_records,
        "error": None,
        "decision": "Completed; pending human review of protocol comparison and shortlist",
        "reasoning": _build_reasoning(model_records, ordinary_refs),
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
        "fold_verification": fold_verification,
        "output_paths": {
            "results_csv": csv_path,
            "results_json": json_path,
            "comparison_md": md_path,
        },
        "journal_paths": journal_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EXP-0006 (5-fold GroupKFold by exact 19-feature V1 profile)."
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

    result = run_exp_0006(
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
