"""Discover saved model artifacts across all three tasks and load curated reports.

Supports the repository's native layouts:
- Classification: ``outputs/models/classification/final_stacking_model.joblib`` and
  ``outputs/models/classification/individual/**/*.joblib`` (36 fitted models).
- Clustering: ``outputs/models/clustering/*.pkl`` (15 collected clustering artifacts).
- Regression: ``outputs/models/regression/*.{joblib,pkl}`` and ``artifacts/*.{joblib,pkl}``.
- Curated reports: ``docs/reports/<task>_summary.csv``, ``docs/reports/*.md``,
  ``docs/reports/diagnostics/<task>/*.csv`` and existing clustering/EDA outputs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_booking.serving.schemas import PRIMARY_METRIC_BY_TASK, TASKS, ModelArtifact
from hotel_booking.utils.paths import (
    PROJECT_ROOT,
    default_artifact_dirs,
    default_output_dir,
    default_report_dir,
)

STAGE_SUFFIXES: dict[str, str] = {
    "baseline": "baseline",
    "tuned": "optimized",
    "optimized": "optimized",
    "optuna": "optimized",
    "ensemble": "ensemble",
    "stacking": "ensemble",
}
STAGE_ORDER = {"ensemble": 0, "optimized": 1, "baseline": 2, "experiment": 3, "custom": 4}

_CLS_FAMILY_LABELS = {
    "hgb": "HGB",
    "rf": "RF",
    "lr": "LR",
    "svm": "SVM",
    "nn": "NN",
    "lgbm": "LightGBM",
}

_CLS_VARIANT_LABELS: dict[str, tuple[str, str]] = {
    "baseline": ("Baseline", "baseline"),
    "tuned": ("Tuned", "optimized"),
    "lda/only": ("LDA(1)", "optimized"),
    "pca/numerical_95": ("Num-PCA(95%)", "optimized"),
    "pca/full_95": ("Full-PCA(95%)", "optimized"),
    "combined/original_lda": ("Orig + OOF-LDA", "optimized"),
    "combined/original_pca_lda": ("Orig + PCA + OOF-LDA", "optimized"),
}

_CLUSTERING_CATALOG: dict[str, tuple[str, str, str, bool]] = {
    # stem -> (display_name, stage, family, supports_live_predict)
    "gmm_optuna_model": ("GMM (Optuna 4D)", "optimized", "gmm", True),
    "kmeans_optuna_model": ("K-Means (Optuna 4D)", "optimized", "kmeans", True),
    "best_tuned_gmm_model": ("GMM (Tuned PCA90)", "optimized", "gmm", True),
    "emeans_optuna_model": ("E-Means (Optuna)", "optimized", "emeans", True),
    "agglomerative_optuna_model": ("Agglomerative (Optuna 4D)", "optimized", "agglomerative", True),
    "hdbscan_continuous_optuna_model": ("HDBSCAN (Continuous FAMD)", "optimized", "hdbscan", True),
    "hdbscan_optuna_model": ("HDBSCAN (Optuna 4D)", "optimized", "hdbscan", True),
    "best_gmm_model": ("GMM (Baseline 4D)", "baseline", "gmm", True),
    "gmm_2d_model": ("GMM (2D PCA)", "optimized", "gmm", True),
    "kmeans_2d_model": ("K-Means (2D PCA)", "optimized", "kmeans", True),
    "emeans_2d_model": ("E-Means (2D PCA)", "optimized", "emeans", True),
    "agglomerative_2d_model": ("Agglomerative (2D PCA)", "optimized", "agglomerative", True),
    "hdbscan_2d_model": ("HDBSCAN (2D PCA)", "optimized", "hdbscan", True),
    "best_emeans_model": ("E-Means (Raw Matrix Only)", "baseline", "emeans", False),
    "best_hdbscan_model": ("HDBSCAN (Fit-Only Baseline)", "baseline", "hdbscan", False),
}

_REGRESSION_CATALOG: dict[str, tuple[str, str, str, bool]] = {
    # stem -> (display_name, stage, family, requires_catboost)
    "regression_v2_final_ensemble": ("V2FinalEnsemble (HGBR+CB+LGBM)", "ensemble", "stacking", True),
    "regression_StackingRegressor_ensemble": ("StackingRegressor (Ensemble)", "ensemble", "stacking", False),
    "regression_WeightedBlending_ensemble": ("WeightedBlending (Ensemble)", "ensemble", "blending", False),
    "regression_MedianVotingRegressor_ensemble": ("MedianVotingRegressor (Ensemble)", "ensemble", "voting", False),
    "regression_TrimmedMeanVotingRegressor_ensemble": ("TrimmedMeanVotingRegressor (Ensemble)", "ensemble", "voting", False),
    "regression_VotingRegressor_ensemble": ("VotingRegressor (Ensemble)", "ensemble", "voting", False),
    "catboost_tuned": ("CatBoost (Tuned)", "optimized", "gbdt", True),
    "hgbr_tuned": ("HistGradientBoosting (Tuned)", "optimized", "gbdt", False),
    "lightgbm_tuned": ("LightGBM (Tuned)", "optimized", "gbdt", False),
    "regression_XGBRegressor_tuned": ("XGBRegressor (Tuned)", "optimized", "gbdt", False),
    "regression_HuberRegressor_tuned": ("HuberRegressor (Tuned)", "optimized", "linear", False),
    "regression_LinearSVR_tuned": ("LinearSVR (Tuned)", "optimized", "linear", False),
    "xgboost_baseline": ("XGBoost (Untuned)", "baseline", "gbdt", False),
    "lightgbm_baseline": ("LightGBM (Untuned)", "baseline", "gbdt", False),
    "hgbr_baseline": ("HistGradientBoosting (Untuned)", "baseline", "gbdt", False),
    "ridge_baseline": ("Ridge (Untuned Baseline)", "baseline", "linear", False),
}


# ---------------------------------------------------------------------------
# Filename & path parsing
# ---------------------------------------------------------------------------


def parse_artifact_filename(path: Path) -> tuple[str | None, str, str]:
    """Return ``(task, model_name, stage)`` for a saved model artifact path."""
    parts_lower = [p.lower() for p in path.parts]
    stem = path.stem

    # 1. Classification native layout: outputs/models/classification/...
    if "classification" in parts_lower or stem == "final_stacking_model":
        if stem == "final_stacking_model":
            return "classification", "Exp 10 - Enhanced All Five", "ensemble"
        if "individual" in parts_lower:
            idx = parts_lower.index("individual")
            rel_parts = list(path.parts[idx + 1 : -1])
            variant_key = "/".join(p.lower() for p in rel_parts)
            family = _CLS_FAMILY_LABELS.get(stem.lower(), stem.upper())
            variant_label, stage = _CLS_VARIANT_LABELS.get(
                variant_key, (variant_key or "Custom", "custom")
            )
            return "classification", f"{family} ({variant_label})", stage
        return "classification", stem, "custom"

    # 2. Clustering native layout: outputs/models/clustering/*.pkl
    if "clustering" in parts_lower or stem in _CLUSTERING_CATALOG:
        if stem in _CLUSTERING_CATALOG:
            name, stage, _, _ = _CLUSTERING_CATALOG[stem]
            return "clustering", name, stage
        return "clustering", stem, "custom"

    # 3. Regression native layout: outputs/models/regression/*.{joblib,pkl}
    if "regression" in parts_lower or stem in _REGRESSION_CATALOG:
        if stem in _REGRESSION_CATALOG:
            name, stage, _, _ = _REGRESSION_CATALOG[stem]
            return "regression", name, stage
        tokens = stem.split("_")
        if tokens and tokens[0].lower() == "regression":
            tokens = tokens[1:]
        if len(tokens) >= 2 and tokens[-1].lower() in STAGE_SUFFIXES:
            return "regression", "_".join(tokens[:-1]), STAGE_SUFFIXES[tokens[-1].lower()]
        return "regression", "_".join(tokens) or stem, "optimized"

    # 4. Generic convention: <task>_<Model>_<stage>.{joblib,pkl}
    if stem == "best_model":
        task = next((p for p in reversed(parts_lower) if p in TASKS), None)
        return task, "best_model", "experiment"

    tokens = stem.split("_")
    if len(tokens) >= 3 and tokens[0].lower() in TASKS and tokens[-1].lower() in STAGE_SUFFIXES:
        return tokens[0].lower(), "_".join(tokens[1:-1]), STAGE_SUFFIXES[tokens[-1].lower()]
    if len(tokens) >= 2 and tokens[0].lower() in TASKS:
        return tokens[0].lower(), "_".join(tokens[1:]), "custom"
    return None, stem, "custom"


def _iter_model_files(root: Path, *, recursive: bool = True) -> list[Path]:
    if not root.is_dir():
        return []
    iterator = root.rglob("*") if recursive else root.glob("*")
    files = [
        p
        for p in iterator
        if p.is_file()
        and p.suffix.lower() in {".joblib", ".pkl"}
        and "metadata" not in p.name.lower()
    ]
    return sorted(files)


# ---------------------------------------------------------------------------
# Report metadata helpers
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _is_placeholder_csv(df: pd.DataFrame | None) -> bool:
    if df is None or df.empty:
        return False
    if "status" in df.columns:
        vals = df["status"].dropna().astype(str).str.lower()
        if not vals.empty and vals.str.contains("placeholder").all():
            return True
    if "notes" in df.columns and len(df) == 1:
        note = str(df["notes"].iloc[0]).lower()
        if "placeholder" in note:
            return True
    return False


def _summary_index(report_dir: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for task in TASKS:
        frame = _read_csv(report_dir / f"{task}_summary.csv")
        if frame is None or "model_name" not in frame.columns:
            continue
        for row in frame.to_dict(orient="records"):
            name = str(row.get("model_name", ""))
            stage = str(row.get("stage", ""))
            key = (task, name, stage)
            if key in index:
                continue
            threshold = _safe_float(row.get("decision_threshold"))
            params = row.get("params")
            if threshold is None and isinstance(params, str) and params.strip().startswith("{"):
                try:
                    threshold = _safe_float(json.loads(params).get("decision_threshold"))
                except (ValueError, AttributeError):
                    threshold = None
            rank = _safe_float(row.get("rank"))
            entry = {
                "rank": int(rank) if rank is not None else None,
                "primary_metric_cv": _safe_float(row.get("primary_value")),
                "primary_metric_holdout": _safe_float(row.get("holdout_value")),
                "decision_threshold": threshold,
                "run_id": str(row["run_id"]) if pd.notna(row.get("run_id")) else None,
                "git_commit": str(row["git_commit"]) if pd.notna(row.get("git_commit")) else None,
                "model_family": row.get("model_family"),
            }
            index[key] = entry
            # Also index by model_name alone as a fallback match.
            index.setdefault((task, name.lower(), "*"), entry)
    return index


def _threshold_lookup(output_dir: Path) -> dict[str, float]:
    path = output_dir / "classification_thresholds.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        name: float(info["threshold"])
        for name, info in data.items()
        if isinstance(info, dict) and _safe_float(info.get("threshold")) is not None
    }


def _classification_raw_id(path: Path) -> str | None:
    parts_lower = [p.lower() for p in path.parts]
    if path.stem == "final_stacking_model":
        return "stacking/exp10"
    if "individual" in parts_lower:
        idx = parts_lower.index("individual")
        rel = Path(*path.parts[idx + 1 :]).with_suffix("").as_posix()
        return rel
    return None


# ---------------------------------------------------------------------------
# Artifact discovery
# ---------------------------------------------------------------------------


def discover_artifacts(
    artifact_dirs: Sequence[str | Path] | None = None,
    report_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    task: str | None = None,
) -> list[ModelArtifact]:
    """Return all discovered model files, sorted best-ranked first within each task."""
    explicit = artifact_dirs is not None and len(artifact_dirs) > 0
    if explicit:
        roots = [(Path(d).expanduser().resolve(), str(d)) for d in artifact_dirs or []]
    else:
        roots = [(d, d.relative_to(PROJECT_ROOT).as_posix() if d.is_relative_to(PROJECT_ROOT) else d.name) for d in default_artifact_dirs()]

    candidates: list[tuple[Path, str]] = []
    for root, source in roots:
        for path in _iter_model_files(root, recursive=True):
            candidates.append((path, source))

    summaries = _summary_index(Path(report_dir) if report_dir else default_report_dir())
    thresholds = _threshold_lookup(Path(output_dir) if output_dir else default_output_dir())

    seen: set[tuple[str, str, str]] = set()
    artifacts: list[ModelArtifact] = []
    for path, source in candidates:
        parsed_task, model_name, stage = parse_artifact_filename(path)
        if parsed_task is None:
            continue
        if task and parsed_task != task:
            continue
        key = (parsed_task, model_name, stage)
        if key in seen:
            continue
        seen.add(key)

        meta = dict(
            summaries.get(key)
            or summaries.get((parsed_task, model_name.lower(), "*"))
            or {}
        )
        extra: dict[str, Any] = {}
        if meta.get("model_family"):
            extra["model_family"] = meta.pop("model_family")
        else:
            meta.pop("model_family", None)

        if parsed_task == "classification":
            raw_id = _classification_raw_id(path)
            if raw_id:
                extra["raw_model_id"] = raw_id
            if path.stem.lower() == "svm":
                extra["score_kind"] = "decision_score"
            else:
                extra["score_kind"] = "probability"
            if path.stem.lower() == "nn" or path.stem == "final_stacking_model":
                extra["requires_torch"] = True

        if parsed_task == "clustering" and path.stem in _CLUSTERING_CATALOG:
            _, _, family, supports_predict = _CLUSTERING_CATALOG[path.stem]
            extra.setdefault("model_family", family)
            extra["supports_live_predict"] = supports_predict

        if parsed_task == "regression" and path.stem in _REGRESSION_CATALOG:
            _, _, family, requires_catboost = _REGRESSION_CATALOG[path.stem]
            extra.setdefault("model_family", family)
            if requires_catboost:
                extra["requires_catboost"] = True

        threshold = meta.pop("decision_threshold", None)
        if parsed_task == "classification" and threshold is None:
            if extra.get("score_kind") == "decision_score":
                threshold = 0.0
            else:
                threshold = thresholds.get(model_name, 0.5)

        stat = path.stat()
        artifacts.append(
            ModelArtifact(
                model_id=f"{parsed_task}/{model_name}/{stage}",
                task=parsed_task,
                model_name=model_name,
                stage=stage,
                path=path,
                source=source,
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M UTC"
                ),
                rank=meta.get("rank"),
                primary_metric_name=PRIMARY_METRIC_BY_TASK.get(parsed_task),
                primary_metric_cv=meta.get("primary_metric_cv"),
                primary_metric_holdout=meta.get("primary_metric_holdout"),
                decision_threshold=threshold if parsed_task == "classification" else None,
                run_id=meta.get("run_id"),
                git_commit=meta.get("git_commit"),
                extra_metadata=extra,
            )
        )

    artifacts.sort(
        key=lambda a: (
            TASKS.index(a.task) if a.task in TASKS else 9,
            not a.extra_metadata.get("supports_live_predict", True),
            a.rank is None,
            a.rank if a.rank is not None else 9999,
            STAGE_ORDER.get(a.stage, 9),
            a.model_name,
        )
    )
    return artifacts


# ---------------------------------------------------------------------------
# Reports bundle (read-only, never raises on missing files)
# ---------------------------------------------------------------------------


def _first_csv(paths: Iterable[Path]) -> pd.DataFrame | None:
    for path in paths:
        frame = _read_csv(path)
        if frame is not None:
            return frame
    return None


def load_reports_bundle(
    report_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Collect curated CSVs, Markdown reports, diagnostics, and EDA figures."""
    reports = Path(report_dir) if report_dir else default_report_dir()
    outputs = Path(output_dir) if output_dir else default_output_dir()
    diag_root = reports / "diagnostics"
    clu_out = PROJECT_ROOT / "src" / "hotel_booking" / "clustering" / "outputs"

    summaries = {
        t: f for t in TASKS if (f := _read_csv(reports / f"{t}_summary.csv")) is not None
    }

    markdown: dict[str, str] = {}
    if reports.is_dir():
        for md in sorted(reports.glob("*.md")):
            try:
                markdown[md.name] = md.read_text(encoding="utf-8")
            except OSError:
                continue

    thresholds_json: dict[str, Any] = {}
    thresholds_path = outputs / "classification_thresholds.json"
    if thresholds_path.is_file():
        try:
            thresholds_json = json.loads(thresholds_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            thresholds_json = {}

    reg_diag_dir = diag_root / "regression"
    clf_diag_dir = diag_root / "classification"
    clu_diag_dir = diag_root / "clustering"

    diagnostics: dict[str, dict[str, Any]] = {
        "regression": {
            "permutation_importance": _first_csv(
                [reg_diag_dir / "permutation_importance.csv"]
            ),
            "residual_slices": _first_csv([reg_diag_dir / "residual_slices.csv"]),
            "holdout_diagnostics": _first_csv(
                [
                    reg_diag_dir / "holdout_diagnostics.csv",
                    reports / "regression_holdout_diagnostics.csv",
                ]
            ),
            "cv_folds": _first_csv([reg_diag_dir / "cv_folds.csv"]),
        },
        "classification": {
            "permutation_importance": _first_csv(
                [clf_diag_dir / "permutation_importance.csv"]
            ),
            "threshold_analysis": _first_csv([clf_diag_dir / "threshold_analysis.csv"]),
            "reliability_table": _first_csv([clf_diag_dir / "reliability_table.csv"]),
            "cv_folds": _first_csv([clf_diag_dir / "cv_folds.csv"]),
            "thresholds_json": thresholds_json,
        },
        "clustering": {
            "segment_profiles": _first_csv(
                [
                    clu_diag_dir / "segment_profiles.csv",
                    clu_out / "gmm_profiling" / "gmm_numeric_profiles.csv",
                    clu_out / "kmeans_profiling" / "kmeans_numeric_profiles.csv",
                ]
            ),
            "cluster_stability": _first_csv(
                [
                    clu_diag_dir / "cluster_stability.csv",
                    clu_out / "partition_agreement_ari.csv",
                ]
            ),
            "feature_dominance": _first_csv(
                [
                    clu_diag_dir / "feature_dominance.csv",
                    clu_out / "decision_tree_profiling" / "cross_model_dt_comparison.csv",
                ]
            ),
            "composite_scores": _first_csv(
                [
                    clu_diag_dir / "composite_scores.csv",
                    outputs / "representativeness" / "summary_metrics.csv",
                ]
            ),
        },
    }

    placeholder_diagnostics: dict[str, list[str]] = {}
    for task_name, tables in diagnostics.items():
        pending = [
            key
            for key, df in tables.items()
            if isinstance(df, pd.DataFrame) and _is_placeholder_csv(df)
        ]
        if pending:
            placeholder_diagnostics[task_name] = pending

    eda_dir = outputs / "eda"
    return {
        "is_demo": False,
        "report_dir": str(reports),
        "summaries": summaries,
        "colab_summaries": {},
        "ensemble_breakdown": _read_csv(reports / "ensemble_breakdown.csv"),
        "markdown_reports": markdown,
        "diagnostics": diagnostics,
        "placeholder_diagnostics": placeholder_diagnostics,
        "eda_images": sorted(eda_dir.glob("*.png")) if eda_dir.is_dir() else [],
        "eda_column_summary": _read_csv(eda_dir / "column_summary.csv"),
        "has_real_reports": bool(summaries),
    }


def build_demo_reports_bundle() -> dict[str, Any]:
    """Clearly-labeled fallback bundle when curated reports are absent or demo mode is checked."""
    split_reg = json.dumps(
        {
            "split_policy": "fixed_80_20_zero_overlap",
            "cv_policy": "5_fold_cv_max_15pct_gap",
            "grouping": "15_col_profile_dedup_train_only",
            "train_rows": 36803,
            "holdout_rows": 10610,
            "note": "DEMO SAMPLE DATA",
        }
    )
    split_cls = json.dumps(
        {
            "split_policy": "stratified_group_80_20",
            "cv_policy": "nested_stratified_group_kfold",
            "grouping": "duplicate_booking_profile_group",
            "train_rows": 42440,
            "holdout_rows": 10610,
            "note": "DEMO SAMPLE DATA",
        }
    )
    split_clu = json.dumps(
        {
            "split_policy": "train_70_val_20_predict_10",
            "cv_policy": "optuna_unsupervised_silhouette",
            "grouping": "leak_free_behavioral_features",
            "train_rows": 37135,
            "holdout_rows": 10610,
            "note": "DEMO SAMPLE DATA",
        }
    )

    def frame(rows: list[tuple], split_json: str) -> pd.DataFrame:
        records = []
        for rank, (stage, family, name, cv, hold, delta) in enumerate(rows, start=1):
            records.append(
                {
                    "rank": rank,
                    "stage": stage,
                    "model_family": family,
                    "model_name": name,
                    "primary_value": cv,
                    "holdout_value": hold,
                    "delta_vs_best_baseline": delta,
                    "run_id": f"demo-{rank:02d}",
                    "git_commit": "demo",
                    "params": split_json,
                }
            )
        return pd.DataFrame.from_records(records)

    summaries = {
        "regression": frame(
            [
                ("ensemble", "stacking", "V2FinalEnsemble (HGBR+CB+LGBM)", 13.9094, 13.6361, -0.2543),
                ("optimized", "gbdt", "HistGradientBoosting (Tuned)", 14.1619, 13.8713, -0.0018),
                ("optimized", "gbdt", "CatBoost (Tuned)", 14.1514, 13.9743, -0.0123),
                ("optimized", "gbdt", "LightGBM (Tuned)", 14.1705, 13.9639, 0.0068),
                ("baseline", "gbdt", "XGBoost (Untuned)", 14.1637, 14.0478, 0.0),
                ("baseline", "linear", "Ridge (Untuned)", 19.4298, 19.8718, 5.2661),
            ],
            split_reg,
        ),
        "classification": frame(
            [
                ("ensemble", "stacking", "Exp 10 - Enhanced All Five", 0.8817, 0.8792, 0.0014),
                ("optimized", "gbdt", "HGB (Tuned)", 0.8803, 0.8770, 0.0),
                ("optimized", "forest", "RF (Orig + OOF-LDA)", 0.8753, None, -0.0050),
                ("optimized", "forest", "RF (Tuned)", 0.8736, None, -0.0067),
                ("optimized", "svm", "SVM (Tuned)", 0.8558, None, -0.0245),
                ("optimized", "linear", "LR (Tuned)", 0.8231, None, -0.0572),
            ],
            split_cls,
        ),
        "clustering": frame(
            [
                ("optimized", "gmm", "GMM (Optuna 4D)", 0.4190, None, 0.0340),
                ("optimized", "kmeans", "K-Means (Optuna 4D)", 0.4175, None, 0.0325),
                ("optimized", "gmm", "GMM (Tuned PCA90)", 0.4165, None, 0.0315),
                ("baseline", "emeans", "E-Means (Baseline 6)", 0.4125, None, 0.0275),
                ("optimized", "agglomerative", "Agglomerative (Optuna 4D)", 0.4112, None, 0.0262),
                ("baseline", "gmm", "GMM (Baseline 4D)", 0.3850, None, 0.0),
            ],
            split_clu,
        ),
    }

    diagnostics = {
        "regression": {
            "permutation_importance": pd.DataFrame(
                {
                    "feature": ["ReservedRoomType", "Agent", "LeadTime", "Meal", "ArrivalDaysSinceStart"],
                    "importance_mean": [14.2, 9.8, 6.4, 5.1, 4.7],
                    "importance_std": [0.18, 0.21, 0.14, 0.09, 0.12],
                }
            ),
            "holdout_diagnostics": pd.DataFrame(
                {
                    "slice": ["Paid (ADR > 0)", "Typical Paid (<= IQR)", "All + Zero Rule", "All (No Rule)"],
                    "dimension": ["evaluation_slice"] * 4,
                    "n": [10421, 10407, 10610, 10610],
                    "mae": [8.23, 8.13, 8.48, 9.68],
                    "bias": [-0.14, -0.03, 0.26, 1.50],
                }
            ),
            "residual_slices": None,
            "cv_folds": None,
        },
        "classification": {
            "permutation_importance": pd.DataFrame(
                {
                    "feature": ["DepositType", "Country", "Agent", "TotalOfSpecialRequests", "LeadTime"],
                    "importance_mean": [0.182, 0.084, 0.071, 0.064, 0.052],
                    "importance_std": [0.004, 0.003, 0.002, 0.002, 0.002],
                }
            ),
            "threshold_analysis": pd.DataFrame(
                {
                    "threshold": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                    "f1": [0.64, 0.68, 0.70, 0.70, 0.67, 0.61],
                    "precision": [0.51, 0.56, 0.60, 0.63, 0.69, 0.76],
                    "recall": [0.91, 0.87, 0.83, 0.79, 0.65, 0.51],
                    "balanced_accuracy": [0.76, 0.78, 0.79, 0.79, 0.77, 0.73],
                }
            ),
            "reliability_table": pd.DataFrame(
                {
                    "bin": [0, 1, 2, 3, 4],
                    "mean_predicted": [0.08, 0.25, 0.48, 0.70, 0.90],
                    "observed_rate": [0.05, 0.21, 0.45, 0.68, 0.92],
                    "n": [3200, 2400, 1900, 1700, 1410],
                }
            ),
            "cv_folds": None,
            "thresholds_json": {"Exp 10 - Enhanced All Five": {"threshold": 0.5, "stage": "ensemble"}},
        },
        "clustering": {
            "segment_profiles": pd.DataFrame(
                {
                    "Cluster": [0, 1, 2, 3],
                    "Persona": [
                        "High-Risk Advance Long Weekend",
                        "Last-Minute Weekday",
                        "Engaged Special-Request Stay",
                        "Short Direct Business",
                    ],
                    "n_bookings": [2455, 2900, 2650, 2605],
                    "share_pct": [23.1, 27.3, 25.0, 24.6],
                    "LeadTime_mean": [95.9, 18.4, 62.1, 11.2],
                }
            ),
            "cluster_stability": None,
            "feature_dominance": pd.DataFrame(
                {
                    "feature": ["HasSpecialReq", "HasWeekend", "LeadTime", "TotalNights"],
                    "val_accuracy": [0.955, 0.941, 0.892, 0.861],
                }
            ),
            "composite_scores": None,
        },
    }

    return {
        "is_demo": True,
        "report_dir": "(demo)",
        "summaries": summaries,
        "colab_summaries": {},
        "ensemble_breakdown": pd.DataFrame(
            {
                "task": ["regression", "classification"],
                "ensemble": ["V2FinalEnsemble (HGBR+CB+LGBM)", "Exp 10 - Enhanced All Five"],
                "constituents": [
                    "HistGradientBoosting; CatBoost; LightGBM (1/3 equal weights + Zero-ADR rule)",
                    "HGB; RF + OOF-LDA; NN + PCA + OOF-LDA; SVM; LR + OOF-LDA",
                ],
                "meta_learner": ["Equal weight (1/3 each)", "StandardScaler + LogisticRegression"],
                "cv_mean": [13.9094, 0.8817],
                "holdout": [13.6361, 0.8792],
            }
        ),
        "markdown_reports": {
            "final_recommendation.md": (
                "# Demo Report\n\n**DEMO SAMPLE DATA** — Curated reports in `docs/reports/` "
                "are loaded automatically when present.\n"
            )
        },
        "diagnostics": diagnostics,
        "placeholder_diagnostics": {},
        "eda_images": [],
        "eda_column_summary": None,
        "has_real_reports": False,
    }
