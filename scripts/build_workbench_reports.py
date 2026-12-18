"""Generate curated workbench reports, dataset snapshot, and diagnostic placeholders.

Reads real artifacts already present in the repository:
- ``data/raw/H2.csv`` -> ``docs/reports/dataset_profile.json``
- ``docs/report/classification/**/*.json`` -> ``docs/reports/classification_report.md``,
  ``docs/reports/classification_summary.csv``, ``docs/reports/classification_leaderboard.md``
- ``docs/regression_v2/FINAL_MODEL_REPORT.md`` -> ``docs/reports/regression_summary.csv``,
  ``docs/reports/regression_leaderboard.md``, ``docs/reports/regression_report.md``,
  ``docs/reports/diagnostics/regression/holdout_diagnostics.csv``
- ``src/hotel_booking/clustering/outputs/**/*`` -> ``docs/reports/clustering_summary.csv``,
  ``docs/reports/clustering_leaderboard.md``, ``docs/reports/clustering_report.md``

Any missing diagnostic CSVs (e.g., classification threshold curves, calibration reliability,
feature importance, regression CV folds) are created as schema-compatible placeholder CSVs
that can be replaced drop-in when the raw CSVs are supplied.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from hotel_booking.services.analysis import analyze_dataset  # noqa: E402
from hotel_booking.utils.paths import (  # noqa: E402
    PROJECT_ROOT,
    default_data_path,
    default_report_dir,
)


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for rec in df.itertuples(index=False):
        vals = []
        for v in rec:
            if pd.isna(v):
                vals.append("—")
            elif isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v).replace("|", "\\|"))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def build_dataset_profile(report_dir: Path) -> None:
    data_path = default_data_path()
    out_path = report_dir / "dataset_profile.json"
    if not data_path.is_file():
        placeholder = {
            "rows": 0,
            "columns": 0,
            "exact_duplicate_rows": 0,
            "is_canceled_counts": {},
            "column_profile": [],
            "note": "PLACEHOLDER — data/raw/H2.csv not found when snapshot was built.",
        }
        out_path.write_text(json.dumps(placeholder, indent=2), encoding="utf-8")
        return

    _, profile, _ = analyze_dataset(data_path)
    out_path.write_text(json.dumps(profile, indent=2, default=str), encoding="utf-8")


def build_classification_reports(report_dir: Path) -> list[dict[str, Any]]:
    cls_root = PROJECT_ROOT / "docs" / "report" / "classification"
    final_meta = _load_json(cls_root / "final_model" / "model_metadata.json") or {}
    hgb_cand = _load_json(cls_root / "hgb" / "hgb_max_gap_0p015_16_features_v5" / "selected_candidate.json") or {}
    hgb_params = _load_json(cls_root / "hgb" / "hgb_max_gap_0p015_16_features_v5" / "selected_parameters.json") or {}
    hgb_feats = _load_json(cls_root / "hgb" / "hgb_optuna_16_features" / "hgb_selected_features.json") or []
    hgb_multi = _load_json(cls_root / "hgb" / "hgb_multiobjective_16_features" / "selected_candidate.json") or {}

    rf_cand = _load_json(cls_root / "rf" / "rf_max_gap_0p015_16_features_v5" / "selected_candidate.json") or {}
    rf_params = _load_json(cls_root / "rf" / "rf_max_gap_0p015_16_features_v5" / "selected_parameters.json") or {}
    rf_feats = _load_json(cls_root / "rf" / "rf_optuna_16_features" / "rf_selected_features.json") or []

    nn_cand = _load_json(cls_root / "nn" / "nn_max_gap_0p015_12_features_v1" / "selected_candidate.json") or {}
    nn_timing = _load_json(cls_root / "nn" / "nn_max_gap_0p015_12_features_v1" / "timing_summary.json") or {}
    nn_single = _load_json(cls_root / "nn" / "nn_single_objective_12_features_v1" / "best_single_objective.json") or {}
    nn_fs = _load_json(cls_root / "nn" / "nn_feature_selection" / "selected_features.json") or {}
    nn_configs = _load_json(cls_root / "nn" / "nn_overfitting_analysis" / "recorded" / "model_configurations.json") or []

    svm_cand = _load_json(cls_root / "svm" / "svm_max_gap_0p015_13_features_v1" / "selected_candidate.json") or {}
    svm_params = _load_json(cls_root / "svm" / "svm_max_gap_0p015_13_features_v1" / "selected_parameters.json") or {}
    svm_feats = _load_json(cls_root / "svm" / "svm_optuna_13_features" / "svm_selected_features.json") or []
    svm_opt_metrics = _load_json(cls_root / "svm" / "svm_optuna_13_features" / "best_svm_metrics.json") or {}

    lr_params = _load_json(cls_root / "lr" / "lr_optuna_14_features" / "best_lr_parameters.json") or {}
    lr_feats = _load_json(cls_root / "lr" / "lr_optuna_14_features" / "lr_selected_features.json") or []

    dr_v2 = _load_json(cls_root / "dimensionality_reduction" / "pca_lda_experiments" / "decisions_summary_v2.json") or {}
    nested_sel = _load_json(cls_root / "stacking" / "nested_stacking_experiments" / "selection_summary.json") or {}
    best_nested = _load_json(cls_root / "stacking" / "stacking" / "best_nested_stacking_summary_both.json") or {}
    best_stack = _load_json(cls_root / "stacking" / "stacking" / "best_stacking_summary_both.json") or {}
    meta_intercept = _load_json(cls_root / "stacking" / "final_model_evaluation" / "meta_model_intercept.json") or {}

    manifest = _load_json(PROJECT_ROOT / "outputs" / "models" / "classification" / "individual" / "manifest.json") or {}

    split_contract = json.dumps(
        {
            "split_policy": "stratified_group_80_20",
            "cv_policy": "nested_stratified_group_kfold_max_gap",
            "grouping": "duplicate_booking_profile_group",
            "train_window": f"{final_meta.get('training_samples', 42440):,} grouped train bookings",
            "holdout_window": f"{final_meta.get('reserved_test_samples', 10610):,} untouched test bookings",
            "decision_threshold": final_meta.get("threshold", 0.5),
            "source": "Compiled from docs/report/classification/**/*.json",
        }
    )

    hgb_m = hgb_cand.get("metrics", {})
    rf_m = rf_cand.get("metrics", {})
    nn_m = nn_cand.get("metrics", {})
    svm_m = svm_cand.get("metrics", {})
    nn_base_m = nn_configs[0].get("metrics", {}) if nn_configs else {}

    # Best individual reference baseline for delta column (use NN Baseline if raw baseline CSVs pending)
    best_baseline_auc = float(nn_base_m.get("val_roc_auc", 0.866433))

    rows: list[dict[str, Any]] = [
        {
            "model_name": "Exp 10 - Enhanced All Five",
            "stage": "ensemble",
            "model_family": "stacking",
            "primary_value": float(final_meta.get("validation_roc_auc", 0.88169)),
            "roc_auc_cv_std": None,
            "holdout_value": float(final_meta.get("test_metrics", {}).get("roc_auc", 0.879241)),
            "test_pr_auc": float(final_meta.get("test_metrics", {}).get("pr_auc", 0.766804)),
            "test_f1": float(final_meta.get("test_metrics", {}).get("f1", 0.699013)),
            "gap_pp": float(final_meta.get("validation_gap_pp", 1.5599)),
            "train_time_sec": None,
            "decision_threshold": float(final_meta.get("threshold", 0.5)),
            "run_id": "exp10-final",
            "git_commit": "json-curated",
            "params": split_contract,
        },
        {
            "model_name": "Exp 4 - HGB + RF + NN (Historical 1.5pp)",
            "stage": "ensemble",
            "model_family": "stacking",
            "primary_value": float(nested_sel.get("best_stacking", {}).get("validation_roc_auc", 0.881099)),
            "roc_auc_cv_std": None,
            "holdout_value": None,
            "test_pr_auc": None,
            "test_f1": float(nested_sel.get("best_stacking", {}).get("validation_f1", 0.697904)),
            "gap_pp": round(float(nested_sel.get("best_stacking", {}).get("generalization_gap", 0.014351)) * 100, 4),
            "train_time_sec": round(float(nested_sel.get("best_stacking", {}).get("training_time", 55.30)), 2),
            "decision_threshold": 0.5,
            "run_id": "exp04-nested",
            "git_commit": "json-curated",
            "params": split_contract,
        },
        {
            "model_name": "HGB (Tuned)",
            "stage": "optimized",
            "model_family": "gbdt",
            "primary_value": float(hgb_m.get("val_roc_auc", 0.880325)),
            "roc_auc_cv_std": float(hgb_m.get("val_roc_auc_std", 0.0)) if hgb_m.get("val_roc_auc_std") is not None else None,
            "holdout_value": 0.877040,
            "test_pr_auc": 0.762221,
            "test_f1": 0.6916,
            "gap_pp": round(float(hgb_m.get("gap_roc_auc", 0.014327)) * 100, 4),
            "train_time_sec": round(float(nested_sel.get("best_individual", {}).get("training_time", 2.51)), 2),
            "decision_threshold": 0.5,
            "run_id": f"hgb-trial-{hgb_cand.get('selected_trial', 69)}",
            "git_commit": "json-curated",
            "params": split_contract,
        },
        {
            "model_name": "RF (Orig + OOF-LDA)",
            "stage": "optimized",
            "model_family": "forest",
            "primary_value": float(dr_v2.get("RF Tuned", {}).get("best_low_gap_cv_auc", 0.8753)),
            "roc_auc_cv_std": None,
            "holdout_value": None,
            "test_pr_auc": None,
            "test_f1": None,
            "gap_pp": float(dr_v2.get("RF Tuned", {}).get("best_low_gap_pp", 1.8)),
            "train_time_sec": None,
            "decision_threshold": 0.5,
            "run_id": "rf-orig-lda",
            "git_commit": "json-curated",
            "params": split_contract,
        },
        {
            "model_name": "RF (Tuned)",
            "stage": "optimized",
            "model_family": "forest",
            "primary_value": float(rf_m.get("val_roc_auc", 0.873605)),
            "roc_auc_cv_std": float(rf_m.get("val_roc_auc_std", 0.0)) if rf_m.get("val_roc_auc_std") is not None else None,
            "holdout_value": None,
            "test_pr_auc": float(rf_m.get("val_pr_auc")) if rf_m.get("val_pr_auc") is not None else None,
            "test_f1": float(rf_m.get("val_f1")) if rf_m.get("val_f1") is not None else None,
            "gap_pp": round(float(rf_m.get("gap_roc_auc", 0.013945)) * 100, 4),
            "train_time_sec": round(float(rf_cand.get("timing", {}).get("average_trial_seconds", 6.71)), 2),
            "decision_threshold": 0.5,
            "run_id": f"rf-trial-{rf_cand.get('selected_trial', 193)}",
            "git_commit": "json-curated",
            "params": split_contract,
        },
        {
            "model_name": "NN (Tuned)",
            "stage": "optimized",
            "model_family": "neural",
            "primary_value": float(nn_m.get("val_roc_auc", 0.8705)),
            "roc_auc_cv_std": float(nn_m.get("val_roc_auc_std", 0.0)) if nn_m.get("val_roc_auc_std") is not None else None,
            "holdout_value": None,
            "test_pr_auc": float(nn_m.get("val_pr_auc")) if nn_m.get("val_pr_auc") is not None else None,
            "test_f1": float(nn_m.get("val_f1")) if nn_m.get("val_f1") is not None else None,
            "gap_pp": round(float(nn_m.get("gap_roc_auc", 0.0135)) * 100, 4),
            "train_time_sec": None,
            "decision_threshold": 0.5,
            "run_id": f"nn-trial-{nn_cand.get('trial_number', 139)}",
            "git_commit": "json-curated",
            "params": split_contract,
        },
        {
            "model_name": "NN (Baseline)",
            "stage": "baseline",
            "model_family": "neural",
            "primary_value": best_baseline_auc,
            "roc_auc_cv_std": float(nn_base_m.get("val_roc_auc_std", 0.002169)),
            "holdout_value": None,
            "test_pr_auc": float(nn_base_m.get("val_pr_auc", 0.749639)),
            "test_f1": float(nn_base_m.get("val_f1", 0.678957)),
            "gap_pp": round(float(nn_base_m.get("gap_roc_auc", 0.011942)) * 100, 4),
            "train_time_sec": None,
            "decision_threshold": 0.5,
            "run_id": "nn-baseline",
            "git_commit": "json-curated",
            "params": split_contract,
        },
        {
            "model_name": "SVM (Tuned)",
            "stage": "optimized",
            "model_family": "svm",
            "primary_value": float(svm_m.get("val_roc_auc", 0.855799)),
            "roc_auc_cv_std": float(svm_m.get("val_roc_auc_std", 0.0)) if svm_m.get("val_roc_auc_std") is not None else None,
            "holdout_value": None,
            "test_pr_auc": float(svm_m.get("val_pr_auc")) if svm_m.get("val_pr_auc") is not None else None,
            "test_f1": float(svm_m.get("val_f1")) if svm_m.get("val_f1") is not None else None,
            "gap_pp": round(float(svm_m.get("gap_roc_auc", 0.013334)) * 100, 4),
            "train_time_sec": round(float(svm_opt_metrics.get("training_time", 56.79)), 2),
            "decision_threshold": 0.0,
            "run_id": f"svm-trial-{svm_cand.get('selected_trial', 31)}",
            "git_commit": "json-curated",
            "params": split_contract,
        },
        {
            "model_name": "LR (Tuned)",
            "stage": "optimized",
            "model_family": "linear",
            "primary_value": float(dr_v2.get("LR Tuned", {}).get("original_cv_auc", 0.8231)),
            "roc_auc_cv_std": None,
            "holdout_value": None,
            "test_pr_auc": None,
            "test_f1": None,
            "gap_pp": float(dr_v2.get("LR Tuned", {}).get("best_low_gap_pp", 0.43)),
            "train_time_sec": None,
            "decision_threshold": 0.5,
            "run_id": "lr-optuna-14f",
            "git_commit": "json-curated",
            "params": split_contract,
        },
    ]

    df = pd.DataFrame(rows).sort_values("primary_value", ascending=False, kind="stable").reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    df["delta_vs_best_baseline"] = (df["primary_value"] - best_baseline_auc).round(6)
    df.to_csv(report_dir / "classification_summary.csv", index=False)

    # Markdown leaderboard
    lb_cols = ["rank", "model_name", "stage", "model_family", "primary_value", "holdout_value", "gap_pp", "delta_vs_best_baseline"]
    lb_md = "# Classification Leaderboard (Compiled from Curated JSON Artifacts)\n\n"
    lb_md += "> Ranked by cross-validation ROC-AUC (higher is better). Additional baseline/PCA CSV rows can be merged once raw CSV files are added.\n\n"
    lb_md += _df_to_markdown(df[lb_cols]) + "\n"
    (report_dir / "classification_leaderboard.md").write_text(lb_md, encoding="utf-8")

    # Rich classification_report.md built from all 40 JSON files
    test_m = final_meta.get("test_metrics", {})
    std_coef = final_meta.get("standardized_coefficients", {})
    raw_coef = final_meta.get("raw_score_coefficients", {})

    lines = [
        "# Classification Experiment Report (Generated from Curated JSON Artifacts)",
        "",
        "This report consolidates all 40 tracked JSON artifacts under `docs/report/classification/` "
        "plus deployment metadata from `outputs/models/classification/individual/manifest.json`.",
        "",
        "## 1. Official Production Ensemble — Experiment 10 (`Exp 10 - Enhanced All Five`)",
        "",
        f"- **Members:** {', '.join(final_meta.get('base_models', []))}",
        f"- **Meta-Learner:** `{final_meta.get('meta_scaler', 'StandardScaler')}` + `{final_meta.get('meta_model', 'Logistic Regression')}`",
        f"- **Split:** `{final_meta.get('training_samples', 42440):,}` grouped training bookings / `{final_meta.get('reserved_test_samples', 10610):,}` untouched test bookings (`random_state={final_meta.get('random_state', 42)}`)",
        f"- **Selection Policy:** Maximum CV generalization gap `<= {final_meta.get('maximum_cv_gap_pp', 2.0):.1f} pp` (relaxed from `1.5 pp` individual limit)",
        f"- **Validation ROC-AUC:** `{final_meta.get('validation_roc_auc', 0.88169):.6f}` (CV gap `{final_meta.get('validation_gap_pp', 1.5599):.4f} pp`)",
        f"- **Decision Threshold:** `{final_meta.get('threshold', 0.5)}` (uncalibrated risk scores: `probability_calibrated={final_meta.get('probability_calibrated', False)}`)",
        "",
        "### Held-Out Test Performance (`n = 10,610`)",
        "",
        "| Metric | Experiment 10 (Ensemble) | Tuned HGB Comparator |",
        "|---|---:|---:|",
        f"| **ROC-AUC** | `{test_m.get('roc_auc', 0.879241):.6f}` | `0.877040` |",
        f"| **PR-AUC** | `{test_m.get('pr_auc', 0.766804):.6f}` | `0.762221` |",
        f"| **Accuracy** | `{test_m.get('accuracy', 0.795947):.4%}` | `78.42%` |",
        f"| **Precision** | `{test_m.get('precision', 0.628029):.4%}` | `60.62%` |",
        f"| **Recall** | `{test_m.get('recall', 0.788088):.4%}` | `80.50%` |",
        f"| **F1 Score** | `{test_m.get('f1', 0.699013):.6f}` | `0.691600` |",
        "",
        "### Meta-Model Weights (Logistic Regression on Standardized Base Scores)",
        "",
        "| Base Member | Standardized Weight | Raw Score Weight |",
        "|---|---:|---:|",
    ]
    for member in final_meta.get("base_models", []):
        lines.append(
            f"| `{member}` | `{std_coef.get(member, 0.0):+.4f}` | `{raw_coef.get(member, 0.0):+.4f}` |"
        )
    lines.extend(
        [
            f"| *Intercept* | `{final_meta.get('standardized_intercept', 0.0):+.4f}` | `{final_meta.get('raw_score_intercept', 0.0):+.4f}` |",
            "",
            "## 2. Constrained Individual Model Tuning (`<= 1.5 pp` Generalization Gap)",
            "",
            "| Model Family | Selected Trial | Features | Val ROC-AUC | Train ROC-AUC | Gap (pp) | Val F1 | Val PR-AUC | Optuna Trials |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| **HistGradientBoosting** | `#{hgb_cand.get('selected_trial', '—')}` | `{len(hgb_feats)}` | `{hgb_m.get('val_roc_auc', 0):.4f}` | `{hgb_m.get('train_roc_auc', 0):.4f}` | `{hgb_m.get('gap_roc_auc', 0)*100:.2f}` | `{hgb_m.get('val_f1', 0):.4f}` | `{hgb_m.get('val_pr_auc', 0):.4f}` | `{hgb_cand.get('completed_trials', '—')}` |",
            f"| **Random Forest** | `#{rf_cand.get('selected_trial', '—')}` | `{len(rf_feats)}` | `{rf_m.get('val_roc_auc', 0):.4f}` | `{rf_m.get('train_roc_auc', 0):.4f}` | `{rf_m.get('gap_roc_auc', 0)*100:.2f}` | `{rf_m.get('val_f1', 0):.4f}` | `{rf_m.get('val_pr_auc', 0):.4f}` | `{rf_cand.get('completed_trials', '—')}` |",
            f"| **Neural Network (MLP)** | `#{nn_cand.get('trial_number', '—')}` | `{nn_cand.get('feature_count', 12)}` | `{nn_m.get('val_roc_auc', 0):.4f}` | `{nn_m.get('train_roc_auc', 0):.4f}` | `{nn_m.get('gap_roc_auc', 0)*100:.2f}` | `{nn_m.get('val_f1', 0):.4f}` | `{nn_m.get('val_pr_auc', 0):.4f}` | `{nn_timing.get('total_completed_trials', '—')}` |",
            f"| **Support Vector Machine** | `#{svm_cand.get('selected_trial', '—')}` | `{len(svm_feats)}` | `{svm_m.get('val_roc_auc', 0):.4f}` | `{svm_m.get('train_roc_auc', 0):.4f}` | `{svm_m.get('gap_roc_auc', 0)*100:.2f}` | `{svm_m.get('val_f1', 0):.4f}` | `{svm_m.get('val_pr_auc', 0):.4f}` | `{svm_cand.get('completed_trials', '—')}` |",
            f"| **Logistic Regression** | `Optuna` | `{len(lr_feats)}` | `{dr_v2.get('LR Tuned', {}).get('original_cv_auc', 0.8231):.4f}` | `—` | `{dr_v2.get('LR Tuned', {}).get('best_low_gap_pp', 0.43):.2f}` | `—` | `—` | `—` |",
            "",
            "### Selected Tuned Hyperparameters & Features",
            "",
            f"- **HGB ({len(hgb_feats)} features):** `{json.dumps(hgb_params)}`",
            f"  - *Unconstrained multi-objective reference (Trial #{hgb_multi.get('selected_trial', '—')}):* Val ROC-AUC `{hgb_multi.get('metrics', {}).get('val_roc_auc', 0):.4f}` with `{hgb_multi.get('metrics', {}).get('gap_roc_auc', 0)*100:.2f} pp` gap (rejected for exceeding 1.5 pp limit).",
            f"- **RF ({len(rf_feats)} features):** `{json.dumps(rf_params)}`",
            f"- **NN ({nn_cand.get('feature_count', 12)} features):** `{json.dumps(nn_cand.get('parameters', {}))}`",
            f"  - *Single-objective reference (Trial #{nn_single.get('trial_number', '—')}):* Val ROC-AUC `{nn_single.get('metrics', {}).get('val_roc_auc', 0):.4f}` with `{nn_single.get('metrics', {}).get('gap_roc_auc', 0)*100:.2f} pp` gap; feature selection baseline (`{nn_fs.get('experiment', '')}`): Val ROC-AUC `{nn_fs.get('validation_roc_auc', 0):.4f}`.",
            f"- **SVM ({len(svm_feats)} features):** `{json.dumps(svm_params)}` (RBF decision score threshold `0.0`; unconstrained Optuna C=3.97 reached `{svm_opt_metrics.get('roc_auc', 0):.4f}` ROC-AUC).",
            f"- **LR ({len(lr_feats)} features):** `{json.dumps(lr_params)}`",
            "",
            "## 3. Dimensionality Reduction Decisions (PCA & Out-of-Fold LDA)",
            "",
            "| Classifier | Original CV AUC | Best Low-Gap Representation | Best CV AUC | Gap (pp) | Recommendation |",
            "|---|---:|---|---:|---:|---|",
        ]
    )
    for model_label, info in dr_v2.items():
        lines.append(
            f"| **{model_label}** | `{info.get('original_cv_auc', 0):.4f}` | {info.get('best_low_gap_method', '—')} | `{info.get('best_low_gap_cv_auc', 0):.4f}` | `{info.get('best_low_gap_pp', 0):.2f}` | {info.get('recommendation', '—')} |"
        )

    lines.extend(
        [
            "",
            "## 4. Historical & Nested Stacking Reference Studies",
            "",
            f"- **Nested Stacking Winner (`<= 1.5 pp` strict limit):** `{nested_sel.get('best_stacking', {}).get('model', 'Exp 4')}` — Val ROC-AUC `{nested_sel.get('best_stacking', {}).get('validation_roc_auc', 0):.6f}`, Gap `{nested_sel.get('best_stacking', {}).get('generalization_gap', 0)*100:.4f} pp`, Fit time `{nested_sel.get('best_stacking', {}).get('training_time', 0):.2f}s`.",
            f"- **Earlier Balanced Nested Stack (`best_nested_stacking_summary_both.json`):** CV ROC-AUC `{best_nested.get('cv_metrics', {}).get('ROC-AUC', 0):.4f}`, Test ROC-AUC `{best_nested.get('test_metrics', {}).get('ROC-AUC', 0):.4f}`, Gap `{best_nested.get('cv_metrics', {}).get('Gap (pp)', 0):.2f} pp` (excluded from final selection due to high gap).",
            f"- **Earlier Tuned Stack (`best_stacking_summary_both.json`):** CV ROC-AUC `{best_stack.get('cv_metrics', {}).get('ROC-AUC', 0):.4f}`, Test ROC-AUC `{best_stack.get('test_metrics', {}).get('ROC-AUC', 0):.4f}`.",
            f"- **Historical Stack Intercept (`meta_model_intercept.json`):** standardized `{meta_intercept.get('standardized_intercept', 0):+.4f}`, raw `{meta_intercept.get('raw_score_intercept', 0):+.4f}`.",
            "",
            "## 5. Deployed Model Artifacts & Pending CSV Placeholders",
            "",
            f"- **Installed local `.joblib` models:** `{manifest.get('individual_count', 35)}` individual pipelines + `1` official Experiment 10 stacking ensemble (`outputs/models/classification/`).",
            "- **Pending raw CSV diagnostics (placeholders created under `docs/reports/diagnostics/classification/`):**",
            "  - `threshold_analysis.csv` — threshold operating sweep (F1 / Precision / Recall / Balanced Accuracy).",
            "  - `reliability_table.csv` — calibration reliability bins (predicted vs. observed cancellation rate).",
            "  - `permutation_importance.csv` — feature importance table.",
            "  - `cv_folds.csv` — per-fold cross-validation breakdown.",
            "",
        ]
    )
    (report_dir / "classification_report.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def build_regression_reports(report_dir: Path) -> None:
    split_contract_v2 = json.dumps(
        {
            "split_policy": "fixed_80_20_zero_overlap",
            "cv_policy": "5_fold_cv_max_15pct_gap",
            "grouping": "15_col_profile_dedup_train_only",
            "train_window": "36,803 unique paid profiles (ADR <= 286.45)",
            "holdout_window": "10,610 raw unseen bookings (10,421 paid + 189 zero-ADR)",
            "source": "docs/regression_v2/FINAL_MODEL_REPORT.md",
        }
    )
    split_contract_exp1 = json.dumps(
        {
            "split_policy": "chronological_holdout",
            "cv_policy": "forward_chaining_group_disjoint",
            "grouping": "near_duplicate_booking_key",
            "train_window": "62,430 bookings (2015-07-01..2017-04-26)",
            "holdout_window": "15,692 bookings (2017-04-27..2017-08-31)",
            "source": "colab_runs/exp1_final_promoted/reports/regression_summary.csv",
        }
    )

    # Exact metrics from docs/regression_v2/FINAL_MODEL_REPORT.md Section 4
    best_baseline_rmse = 14.1637  # XGBoost (Untuned) CV RMSE
    v2_rows = [
        ("ensemble", "stacking", "V2FinalEnsemble (HGBR+CB+LGBM)", 13.9094, 0.3052, 13.6361, 14.6635, 8.2304, 0.8775, 12.58, "v2-final-ensemble"),
        ("optimized", "gbdt", "CatBoost (Tuned)", 14.1514, None, 13.9743, 14.9582, 8.6413, 0.8714, 11.00, "v2-catboost-tuned"),
        ("optimized", "gbdt", "HistGradientBoosting (Tuned)", 14.1619, None, 13.8713, 14.8349, 8.4277, 0.8733, 14.34, "v2-hgbr-tuned"),
        ("baseline", "gbdt", "XGBoost (Untuned)", 14.1637, None, 14.0478, 15.0392, 8.4673, 0.8700, 29.91, "v2-xgboost-base"),
        ("optimized", "gbdt", "LightGBM (Tuned)", 14.1705, None, 13.9639, 14.9166, 8.3914, 0.8716, 12.95, "v2-lgbm-tuned"),
        ("baseline", "gbdt", "LightGBM (Untuned)", 14.6359, None, 14.6642, 15.6162, 9.2270, 0.8584, 8.51, "v2-lgbm-base"),
        ("baseline", "gbdt", "HistGradientBoosting (Untuned)", 14.7094, None, 14.7260, 15.6826, 9.2584, 0.8572, 9.00, "v2-hgbr-base"),
        ("baseline", "linear", "Ridge (Untuned Baseline)", 19.4298, None, 19.8718, 20.6562, 14.0674, 0.7399, 2.71, "v2-ridge-base"),
    ]
    records: list[dict[str, Any]] = []
    for stage, fam, name, cv, cv_std, hold_paid, hold_all, mae, r2, gap, rid in v2_rows:
        records.append(
            {
                "stage": stage,
                "model_family": fam,
                "model_name": name,
                "eval_protocol": "V2 Paid 80/20 (17f)",
                "primary_value": cv,
                "rmse_cv_std": cv_std,
                "rmse_core_cv": None,
                "holdout_value": hold_paid,
                "holdout_all_hybrid": hold_all,
                "cv_mae": None,
                "paid_test_mae": mae,
                "paid_test_r2": r2,
                "test_gap_pct": gap,
                "train_time_sec": None,
                "delta_vs_best_baseline": round(cv - best_baseline_rmse, 4),
                "run_id": rid,
                "git_commit": "regression-v2",
                "params": split_contract_v2,
            }
        )

    # Exact tracked metrics for the Chronological H2 (23f) models (matched by MLflow run_id
    # in colab_runs/exp1_final_promoted/reports/regression_summary.csv):
    # - 8 tuned/ensemble models (live inference + leaderboard)
    # - 14 untuned baseline models (leaderboard only; excludes LGBM/CatBoost/HGB baselines)
    # Tuple: (stage, family, name, rmse_cv, rmse_cv_std, rmse_core_cv, rmse_holdout, mae_cv, mae_holdout, r2_holdout, train_s, run_id)
    exp1_rows = [
        ("ensemble", "voting", "MedianVotingRegressor (Ensemble)", 26.9167, 14.2942, 19.6727, 21.9683, 14.0042, 15.4493, 0.6866, 751.16, "52798c2e771d41e8bab55e55aeb9d95a"),
        ("ensemble", "voting", "TrimmedMeanVotingRegressor (Ensemble)", 27.0295, 14.1910, 19.7285, 22.5470, 13.9865, 15.9135, 0.6699, 548.97, "8c8e00501f284c81a6a907c27710a156"),
        ("ensemble", "voting", "VotingRegressor (Ensemble)", 27.1273, 14.2397, 19.8766, 21.7714, 14.1843, 15.3171, 0.6922, 753.97, "9004b90e52704edca870367bdef38d44"),
        ("baseline", "gbdt", "DetrendedXGBRegressor (Untuned)", 27.5037, 14.4261, 20.4734, 20.6781, 14.9212, 14.6217, 0.7224, 209.94, "3ba3012aeb7d4fe6900da52f92679161"),
        ("ensemble", "blending", "WeightedBlending (Ensemble)", 27.5054, 13.9478, 20.1254, 23.6758, 14.2515, 16.8570, 0.6360, 461.41, "302ea77313e64c0f87db776c32250360"),
        ("baseline", "gbdt", "LogXGBRegressor (Untuned)", 27.5519, 13.9472, 20.3058, 24.1200, 14.3803, 17.3208, 0.6222, 25.10, "a18b531e2757498a9ddaf113933bd7a6"),
        ("baseline", "gbdt", "LogXGBTE100Regressor (Untuned)", 27.7654, 13.9258, 20.5352, 24.1975, 14.5411, 17.2569, 0.6198, 29.68, "8c5078ef21134ec290c2739c31385b30"),
        ("optimized", "linear", "HuberRegressor (Tuned)", 27.9614, 14.0288, 20.9180, 24.5982, 15.3713, 17.8325, 0.6071, 121.63, "4b38e748ef384542a1338a84aa2a8cd6"),
        ("baseline", "linear", "HuberRegressor (Untuned)", 27.9614, 14.0288, 20.9180, 24.5982, 15.3713, 17.8325, 0.6071, 125.39, "787ec7b1303146a8ba50cfc3375acc47"),
        ("baseline", "gbdt", "DetrendedXGBPHubRegressor (Untuned)", 28.0035, 14.6040, 21.1876, 20.6719, 15.3060, 14.4823, 0.7225, 211.22, "4081f9e286154c679354846e6f31ff7e"),
        ("ensemble", "stacking", "StackingRegressor (Ensemble)", 28.1322, 15.0174, 21.7597, 21.4962, 16.6048, 15.3544, 0.7000, 481.09, "915540faa96e4cb9b8597079b10a699a"),
        ("optimized", "gbdt", "XGBRegressor (Tuned)", 28.1842, 14.0822, 21.2248, 22.7730, 15.0871, 15.9420, 0.6632, 14.97, "89108a251eb14337857c58117968d4c2"),
        ("baseline", "gbdt", "XGBRegressor (Untuned)", 28.1842, 14.0822, 21.2248, 22.7730, 15.0871, 15.9420, 0.6632, 15.36, "cdd3bdd9debc4a6d826d28544f0669e7"),
        ("optimized", "linear", "LinearSVR (Tuned)", 28.7295, 14.6638, 22.2555, 24.4959, 16.5912, 17.7328, 0.6104, 16.71, "49be4d2049c3497abb0fce6377f2d5ff"),
        ("baseline", "linear", "LinearSVR (Untuned)", 28.7295, 14.6638, 22.2555, 24.4959, 16.5912, 17.7328, 0.6104, 16.38, "d40393e3683b46e089d0be301d79db4d"),
        ("baseline", "linear", "Ridge (Untuned · H2)", 29.0514, 15.8409, 23.2584, 24.0590, 17.9708, 17.4903, 0.6241, 10.60, "757199d4550e40cb9dea1e029311e409"),
        ("baseline", "forest", "RandomForestRegressor (Untuned)", 29.9418, 13.5714, 22.9728, 27.4903, 16.3949, 20.3694, 0.5093, 38.83, "ac49eec9f4be4567a5f7037c69f6c497"),
        ("baseline", "gbdt", "TrendResidualRegressor (Untuned)", 31.1040, 13.2644, 24.0815, 26.6966, 17.9654, 19.0780, 0.5372, 86.43, "40695126d73b4c2e92963fa200a595bb"),
        ("baseline", "neural", "MLPRegressor (Untuned)", 32.4879, 13.6811, 26.3527, 23.7546, 19.2853, 18.0453, 0.6336, 125.46, "2b5941d6342c430785d46dc177410e59"),
        ("baseline", "linear", "ElasticNet (Untuned)", 34.2251, 11.8310, 27.6413, 35.5777, 20.9676, 25.6624, 0.1781, 11.57, "518b5b391dbd442c96a32336f7c6b7e4"),
        ("baseline", "linear", "Lasso (Untuned)", 34.9848, 15.8187, 30.0257, 30.3556, 24.2729, 21.5827, 0.4017, 13.25, "66f9881404984fb783689f6176f75945"),
        ("baseline", "forest", "ExtraTreesRegressor (Untuned)", 39.0865, 14.4698, 31.9767, 28.0785, 18.1115, 20.6704, 0.4881, 51.19, "a46afd7275eb4bafb61ae4bf4b74594a"),
    ]
    for stage, fam, name, rmse_cv, rmse_std, rmse_core, rmse_hold, mae_cv, mae_hold, r2_hold, train_s, rid in exp1_rows:
        records.append(
            {
                "stage": stage,
                "model_family": fam,
                "model_name": name,
                "eval_protocol": "Chronological H2 (23f)",
                "primary_value": rmse_cv,
                "rmse_cv_std": rmse_std,
                "rmse_core_cv": rmse_core,
                "holdout_value": rmse_hold,
                "holdout_all_hybrid": None,
                "cv_mae": mae_cv,
                "paid_test_mae": mae_hold,
                "paid_test_r2": r2_hold,
                "test_gap_pct": None,
                "train_time_sec": train_s,
                "delta_vs_best_baseline": round(rmse_cv - best_baseline_rmse, 4),
                "run_id": rid,
                "git_commit": "exp1-promoted",
                "params": split_contract_exp1,
            }
        )

    df = pd.DataFrame(records).sort_values("primary_value", ascending=True, kind="stable").reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    df.to_csv(report_dir / "regression_summary.csv", index=False)

    lb_cols = [
        "rank",
        "model_name",
        "stage",
        "model_family",
        "eval_protocol",
        "primary_value",
        "holdout_value",
        "cv_mae",
        "paid_test_mae",
        "paid_test_r2",
        "delta_vs_best_baseline",
    ]
    lb_md = (
        "# Regression Leaderboard (ADR · € RMSE)\n\n"
        "> **Note on evaluation protocols:** `V2 Paid 80/20 (17f)` models are scored on deduplicated paid bookings "
        "(`ADR <= 286.45` in training, 5-fold CV). `Chronological H2 (23f)` models (imported from `mlartifacts` / "
        "`exp1_final_promoted`) were trained and evaluated on a chronological summer-2017 holdout including raw "
        "extreme ADR outliers (explaining their higher raw RMSE vs. `rmse_core_cv` and `cv_mae`).\n\n"
        + _df_to_markdown(df[lb_cols])
        + "\n"
    )
    (report_dir / "regression_leaderboard.md").write_text(lb_md, encoding="utf-8")

    # Copy the authoritative FINAL_MODEL_REPORT.md to docs/reports/regression_report.md
    src_report = PROJECT_ROOT / "docs" / "regression_v2" / "FINAL_MODEL_REPORT.md"
    if src_report.is_file():
        shutil.copy2(src_report, report_dir / "regression_report.md")

    # Real holdout diagnostic slice table from FINAL_MODEL_REPORT.md Section 4
    diag_dir = report_dir / "diagnostics" / "regression"
    diag_dir.mkdir(parents=True, exist_ok=True)
    holdout_slices = pd.DataFrame(
        [
            {"dimension": "evaluation_slice", "slice": "Paid Bookings (ADR > 0)", "n": 10421, "rmse": 13.6361, "mae": 8.2304, "r2": 0.8775, "bias": -0.14},
            {"dimension": "evaluation_slice", "slice": "Typical Paid (0 < ADR <= 286.45)", "n": 10407, "rmse": 13.1081, "mae": 8.1315, "r2": 0.8827, "bias": -0.03},
            {"dimension": "evaluation_slice", "slice": "All Bookings (+ Zero-ADR Rule)", "n": 10610, "rmse": 14.6635, "mae": 8.4786, "r2": 0.8746, "bias": 0.26},
            {"dimension": "evaluation_slice", "slice": "All Bookings (No Zero-ADR Rule)", "n": 10610, "rmse": 18.3179, "mae": 9.6770, "r2": 0.8042, "bias": 1.50},
        ]
    )
    holdout_slices.to_csv(diag_dir / "holdout_diagnostics.csv", index=False)


def build_clustering_reports(report_dir: Path) -> None:
    clu_out = PROJECT_ROOT / "src" / "hotel_booking" / "clustering" / "outputs"
    split_contract = json.dumps(
        {
            "split_policy": "train_70_val_20_predict_10",
            "cv_policy": "optuna_unsupervised_silhouette",
            "grouping": "leak_free_2d_pca_4d_trial_a_and_continuous_famd",
            "train_window": "37,135 train bookings",
            "holdout_window": "10,610 validation + 5,305 holdout bookings",
            "source": "src/hotel_booking/clustering/outputs/*_optuna/ + *_profiling_2d/ + hdbscan_continuous/",
        }
    )

    rows: list[dict[str, Any]] = []

    def _add(
        name: str,
        stage: str,
        family: str,
        sil: float,
        db: float | None,
        ch: float | None,
        k: int | None,
        fit_s: float | None,
        rid: str,
        *,
        feature_space: str,
        sil_4d_ref: float | None = None,
    ) -> None:
        rows.append(
            {
                "stage": stage,
                "model_family": family,
                "model_name": name,
                "feature_space": feature_space,
                "primary_value": round(float(sil), 4),
                "silhouette_4d_ref": (
                    round(float(sil_4d_ref), 4)
                    if sil_4d_ref is not None and pd.notna(sil_4d_ref)
                    else None
                ),
                "holdout_value": None,
                "davies_bouldin": round(float(db), 4) if db is not None and pd.notna(db) else None,
                "calinski_harabasz": round(float(ch), 2) if ch is not None and pd.notna(ch) else None,
                "n_clusters": int(k) if k is not None and pd.notna(k) else None,
                "train_time_sec": round(float(fit_s), 3) if fit_s is not None and pd.notna(fit_s) else None,
                "run_id": rid,
                "git_commit": "clustering-v2",
                "params": split_contract,
            }
        )

    # Read each real 4D Trial A baseline_vs_tuned CSV
    specs = [
        ("gmm_optuna/baseline_vs_tuned_gmm.csv", "gmm", {"Baseline GMM": ("GMM (Baseline 4D)", "baseline"), "Optuna-Tuned GMM": ("GMM (Optuna 4D)", "optimized")}),
        ("kmeans_optuna/baseline_vs_tuned_kmeans.csv", "kmeans", {"Baseline K-Means": ("K-Means (Baseline 4D)", "baseline"), "Optuna-Tuned K-Means": ("K-Means (Optuna 4D)", "optimized")}),
        ("agglomerative_optuna/baseline_vs_tuned_agglomerative.csv", "agglomerative", {"Baseline Agglomerative": ("Agglomerative (Baseline 4D)", "baseline"), "Optuna-Tuned Agglomerative": ("Agglomerative (Optuna 4D)", "optimized")}),
        ("hdbscan_optuna/baseline_vs_tuned_hdbscan.csv", "hdbscan", {"Baseline HDBSCAN": ("HDBSCAN (Baseline 4D)", "baseline"), "Optuna-Tuned HDBSCAN": ("HDBSCAN (Optuna 4D)", "optimized")}),
    ]
    for rel, fam, mapping in specs:
        fp = clu_out / rel
        if not fp.is_file():
            continue
        df_src = pd.read_csv(fp)
        for rec in df_src.to_dict(orient="records"):
            variant = str(rec.get("variant", ""))
            if variant not in mapping:
                continue
            name, stage = mapping[variant]
            k_val = rec.get("n_clusters", rec.get("n_components"))
            _add(
                name,
                stage,
                fam,
                rec["val_silhouette"],
                rec.get("val_davies_bouldin"),
                rec.get("val_calinski_harabasz"),
                k_val,
                rec.get("fit_time_sec"),
                f"{fam}-{stage}",
                feature_space="4D Trial A",
                sil_4d_ref=rec["val_silhouette"],
            )

    # Add GMM Tuned PCA90
    gmm_tuned_csv = clu_out / "gmm_tuned" / "gmm_baseline_vs_tuned.csv"
    if gmm_tuned_csv.is_file():
        gt = pd.read_csv(gmm_tuned_csv)
        val_row = gt[(gt["model"] == "tuned_gmm_optuna") & (gt["split"] == "validation_20pct")]
        if not val_row.empty:
            r = val_row.iloc[0]
            _add(
                "GMM (Tuned PCA90)",
                "optimized",
                "gmm",
                r["silhouette"],
                r.get("davies_bouldin"),
                r.get("calinski_harabasz"),
                r.get("n_components"),
                r.get("fit_time_sec"),
                "gmm-pca90",
                feature_space="PCA90",
            )

    # Add E-Means Optuna (4D Trial A)
    em_csv = clu_out / "emeans_optuna" / "baseline_vs_tuned_emeans.csv"
    if em_csv.is_file():
        em = pd.read_csv(em_csv)
        for rec in em.to_dict(orient="records"):
            var = str(rec.get("variant", ""))
            name = "E-Means (Optuna)" if "optuna" in var else "E-Means (Baseline)"
            stage = "optimized" if "optuna" in var else "baseline"
            _add(
                name,
                stage,
                "emeans",
                rec["val_silhouette"],
                rec.get("val_davies_bouldin"),
                rec.get("val_calinski_harabasz"),
                rec.get("n_clusters"),
                rec.get("fit_time_sec"),
                f"emeans-{stage}",
                feature_space="4D Trial A",
                sil_4d_ref=rec["val_silhouette"],
            )

    # Add all 5 2D PCA profiled models
    specs_2d = [
        ("gmm_profiling_2d/gmm_2d_metrics.csv", "GMM (2D PCA)", "gmm", "gmm-2d-pca"),
        ("kmeans_profiling_2d/kmeans_2d_metrics.csv", "K-Means (2D PCA)", "kmeans", "kmeans-2d-pca"),
        ("emeans_profiling_2d/emeans_2d_metrics.csv", "E-Means (2D PCA)", "emeans", "emeans-2d-pca"),
        ("agglomerative_profiling_2d/agglomerative_2d_metrics.csv", "Agglomerative (2D PCA)", "agglomerative", "agglomerative-2d-pca"),
        ("hdbscan_profiling_2d/hdbscan_2d_metrics.csv", "HDBSCAN (2D PCA)", "hdbscan", "hdbscan-2d-pca"),
    ]
    for rel, name, fam, rid in specs_2d:
        fp = clu_out / rel
        if not fp.is_file():
            continue
        df_2d = pd.read_csv(fp)
        if df_2d.empty:
            continue
        rec = df_2d.iloc[0].to_dict()
        _add(
            name,
            "optimized",
            fam,
            rec["val_silhouette"],
            rec.get("val_davies_bouldin"),
            rec.get("val_calinski_harabasz"),
            rec.get("n_clusters"),
            rec.get("fit_time_sec"),
            rid,
            feature_space="2D PCA",
            sil_4d_ref=rec.get("val_silhouette_in_4d_ref"),
        )

    # Add HDBSCAN Continuous FAMD + PCA3
    hdb_cont_cmp = clu_out / "hdbscan_continuous" / "old_vs_new_hdbscan_comparison.csv"
    hdb_cont_metrics = (
        clu_out / "hdbscan_profiling" / "continuous_famd_pca3" / "hdbscan_continuous_famd_pca3_metrics.csv"
    )
    if hdb_cont_cmp.is_file():
        hc = pd.read_csv(hdb_cont_cmp)
        tuned = hc[
            hc["pipeline"].astype(str).str.contains("Continuous", case=False, na=False)
            & hc["variant"].astype(str).str.contains("Optuna", case=False, na=False)
        ]
        if not tuned.empty:
            r = tuned.iloc[0]
            _add(
                "HDBSCAN (Continuous FAMD)",
                "optimized",
                "hdbscan",
                r["val_silhouette"],
                r.get("val_davies_bouldin"),
                r.get("val_calinski_harabasz"),
                r.get("n_clusters"),
                r.get("fit_time_sec"),
                "hdbscan-continuous-famd",
                feature_space="Continuous FAMD",
            )
    elif hdb_cont_metrics.is_file():
        hm = pd.read_csv(hdb_cont_metrics)
        if not hm.empty:
            r = hm.iloc[0]
            _add(
                "HDBSCAN (Continuous FAMD)",
                "optimized",
                "hdbscan",
                r["val_silhouette"],
                r.get("val_davies_bouldin"),
                r.get("val_calinski_harabasz"),
                r.get("n_clusters"),
                None,
                "hdbscan-continuous-famd",
                feature_space="Continuous FAMD",
            )

    df = pd.DataFrame(rows)
    df["combined_score"] = 0.5 * df["primary_value"] + 0.5 * (1.0 / (1.0 + df["davies_bouldin"]))
    df = df.sort_values(
        ["combined_score", "primary_value", "davies_bouldin"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    baselines = df[df["stage"] == "baseline"]["combined_score"]
    best_base = float(baselines.max()) if not baselines.empty else 0.4495
    df["delta_vs_best_baseline"] = (df["combined_score"] - best_base).round(4)
    df["combined_score"] = df["combined_score"].round(4)
    df.to_csv(report_dir / "clustering_summary.csv", index=False)

    lb_cols = [
        "rank",
        "model_name",
        "stage",
        "model_family",
        "feature_space",
        "combined_score",
        "primary_value",
        "davies_bouldin",
        "silhouette_4d_ref",
        "calinski_harabasz",
        "n_clusters",
        "delta_vs_best_baseline",
    ]
    lb_md = (
        "# Clustering Leaderboard (Ranked by Silhouette + Davies–Bouldin)\n\n"
        "> **Ranking formula:** `combined_score = 0.5 × Silhouette + 0.5 × (1 / (1 + Davies–Bouldin))` "
        "(higher is better — rewards both high Silhouette and low Davies–Bouldin equally).\n"
        "> **Note on feature spaces:** `2D PCA` models are scored in the 2D PCA projection (`67.57%` "
        "explained variance); `silhouette_4d_ref` reports their silhouette evaluated back in the full 4D "
        "reference space (`0.3253–0.3474`) for direct comparison with `4D Trial A` models.\n\n"
        + _df_to_markdown(df[lb_cols])
        + "\n"
    )
    (report_dir / "clustering_leaderboard.md").write_text(lb_md, encoding="utf-8")

    # Build clustering_report.md combining leaderboard + GMM segment profiles + DT fidelity
    lines = [
        "# Clustering & Customer Segmentation Report",
        "",
        "Consolidates Optuna hyperparameter optimization, 2D PCA projection models, continuous FAMD experiments, "
        "cluster profiling, decision-tree interpretability, and stability analysis across all 5 clustering families "
        "(`GMM`, `K-Means`, `E-Means`, `Agglomerative`, `HDBSCAN`).",
        "",
        "## 1. Model Comparison (Validation Set · `n = 10,610`)",
        "",
        "> Ranked jointly by **Silhouette** (↑) and **Davies–Bouldin** (↓) via "
        "`combined_score = 0.5 × Silhouette + 0.5 × 1 / (1 + Davies–Bouldin)`. "
        "`2D PCA` scores are computed in the 2-component PCA space (`67.57%` variance); "
        "compare `silhouette_4d_ref` for apples-to-apples scoring against `4D Trial A` models.",
        "",
        _df_to_markdown(df[lb_cols]),
        "",
        "## 2. Collected Local Model Artifacts (`outputs/models/clustering/`)",
        "",
        "All 15 trained clustering `.pkl` files have been consolidated into `outputs/models/clustering/`. "
        "Thirteen models expose direct `.predict()` inference in **Live Inference** (including all 5 `2D PCA` "
        "models and soft cluster membership probabilities for all 4 GMM variants).",
        "",
    ]
    dt_summary = clu_out / "decision_tree_profiling" / "cross_model_dt_summary.md"
    if dt_summary.is_file():
        lines.extend(["## 3. Surrogate Decision-Tree Interpretability Summary", "", dt_summary.read_text(encoding="utf-8")])
    (report_dir / "clustering_report.md").write_text("\n".join(lines), encoding="utf-8")


def build_ensemble_and_final_recommendation(report_dir: Path) -> None:
    ens = pd.DataFrame(
        [
            {
                "task": "regression",
                "ensemble": "V2FinalEnsemble (HGBR+CB+LGBM)",
                "constituents": "HistGradientBoosting (Tuned); CatBoost (Tuned); LightGBM (Tuned) + Hybrid Zero-ADR Rule",
                "meta_learner": "Equal weight (1/3 each, zero fitted blend weights)",
                "cv_mean": 13.9094,
                "holdout": 13.6361,
            },
            {
                "task": "regression",
                "ensemble": "MedianVotingRegressor (Ensemble)",
                "constituents": "LogXGB; LogXGBTE100; LogLGBM; DetrendedLGBM; DetrendedXGB; DetrendedXGBPHub",
                "meta_learner": "Pointwise median across 6 members (Chronological H2)",
                "cv_mean": 26.9167,
                "holdout": 21.9683,
            },
            {
                "task": "regression",
                "ensemble": "TrimmedMeanVotingRegressor (Ensemble)",
                "constituents": "LogXGB; LogXGBTE100; LogLGBM; DetrendedLGBM; DetrendedXGB",
                "meta_learner": "Trimmed mean (trim_count=1, Chronological H2)",
                "cv_mean": 27.0295,
                "holdout": 22.5470,
            },
            {
                "task": "regression",
                "ensemble": "VotingRegressor (Ensemble)",
                "constituents": "LogXGB; LogXGBTE100; LogLGBM; DetrendedLGBM; DetrendedXGB; DetrendedXGBPHub",
                "meta_learner": "Unweighted mean across 6 members (Chronological H2)",
                "cv_mean": 27.1273,
                "holdout": 21.7714,
            },
            {
                "task": "regression",
                "ensemble": "WeightedBlending (Ensemble)",
                "constituents": "LogXGB; LogXGBTE100; LogLGBM; HuberRegressor",
                "meta_learner": "Shrunk L1 simplex on OOF (weights 0.256 / 0.249 / 0.228 / 0.267)",
                "cv_mean": 27.5054,
                "holdout": 23.6758,
            },
            {
                "task": "regression",
                "ensemble": "StackingRegressor (Ensemble)",
                "constituents": "LogXGB; LogXGBTE100; LogLGBM; HuberRegressor",
                "meta_learner": "Ridge(alpha=100.0, positive=True) on forward-chain OOF",
                "cv_mean": 28.1322,
                "holdout": 21.4962,
            },
            {
                "task": "classification",
                "ensemble": "Exp 10 - Enhanced All Five",
                "constituents": "HGB (Tuned); RF (Orig+OOF-LDA); NN (Orig+PCA+OOF-LDA); SVM (Tuned); LR (Orig+OOF-LDA)",
                "meta_learner": "StandardScaler + LogisticRegression (OOF nested stack)",
                "cv_mean": 0.8817,
                "holdout": 0.8792,
            },
            {
                "task": "classification",
                "ensemble": "Exp 4 - HGB + RF + NN (Historical 1.5pp)",
                "constituents": "HGB (Tuned); RF (Tuned); NN (Tuned)",
                "meta_learner": "StandardScaler + LogisticRegression",
                "cv_mean": 0.8811,
                "holdout": None,
            },
        ]
    )
    ens.to_csv(report_dir / "ensemble_breakdown.csv", index=False)

    rec = """# Final Model Recommendations — City Hotel Booking ML

## 1. Regression (`ADR` Nightly Rate Forecast)
- **Recommended Champion:** **V2 Top-3 Equal-Weight Ensemble (`1/3 HGBR + 1/3 CatBoost + 1/3 LightGBM`) + Hybrid Zero-ADR Rule**
- **Performance:** 5-Fold CV RMSE **`13.9094 ± 0.3052`**, Held-Out Paid Test RMSE **`13.6361`** (MAE `8.23`, R² `0.8775`, gap `12.58%`), All-Bookings Test RMSE **`14.6635`** (saving `-3.6544` RMSE via the deterministic zero-ADR rule).
- **Local Serving Status:** **12** fitted `.joblib` regression models installed in `outputs/models/regression/` (V2 tuned GBDTs & final ensemble plus tuned H2 baselines and multi-model ensembles).

## 2. Classification (`IsCanceled` Cancellation Risk)
- **Recommended Champion:** **Experiment 10 — Enhanced All Five** (`HGB + RF_LDA + NN_PCA_LDA + SVM + LR_LDA`)
- **Performance:** Validation ROC-AUC **`0.881690`** (gap `1.56 pp`), Untouched Test ROC-AUC **`0.879241`**, PR-AUC **`0.766804`**, F1 **`0.6990`**, Accuracy **`79.59%`**.
- **Fast / PyTorch-Free Alternative:** **HGB (Tuned)** achieves **`0.877040`** Test ROC-AUC with `80.50%` recall and millisecond latency without requiring PyTorch.
- **Local Serving Status:** All **36** fitted `.joblib` models installed in `outputs/models/classification/`.

## 3. Clustering (Booking Persona Segmentation)
- **2D PCA Projection Leaders (`67.57%` variance):** **HDBSCAN (2D PCA)** (`0.5466`), **K-Means (2D PCA)** & **E-Means (2D PCA)** (`0.5457`), **GMM (2D PCA)** (`0.5455`, Davies–Bouldin `0.5768`), and **Agglomerative (2D PCA)** (`0.5413`) — with 4D reference silhouettes of `0.3253–0.3474`.
- **Full 4D Space Champions:** **GMM (Optuna 4D)** (Silhouette **`0.4190`**, Davies–Bouldin **`0.8999`**, soft segment probabilities) and **K-Means (Optuna 4D)** (Silhouette **`0.4175`**, 6 balanced segments), complemented by **HDBSCAN (Continuous FAMD)** (`96.51%` depth-3 decision-tree fidelity).
- **Local Serving Status:** All **15** `.pkl` artifacts consolidated in `outputs/models/clustering/` (13 directly callable in Live Inference).
"""
    (report_dir / "final_recommendation.md").write_text(rec, encoding="utf-8")


def build_diagnostic_placeholders(report_dir: Path) -> None:
    """Create schema-matched placeholder CSVs for diagnostics not yet supplied."""
    placeholders: dict[Path, pd.DataFrame] = {
        report_dir / "diagnostics" / "regression" / "permutation_importance.csv": pd.DataFrame(
            columns=["feature", "importance_mean", "importance_std", "status"],
            data=[["PENDING_UPLOAD", None, None, "placeholder — replace with regression permutation_importance.csv"]],
        ),
        report_dir / "diagnostics" / "regression" / "residual_slices.csv": pd.DataFrame(
            columns=["dimension", "slice", "n", "mae", "bias", "status"],
            data=[["placeholder", "PENDING_UPLOAD", None, None, None, "placeholder — replace with regression residual_slices.csv"]],
        ),
        report_dir / "diagnostics" / "regression" / "cv_folds.csv": pd.DataFrame(
            columns=["fold", "model", "train_rmse", "val_rmse", "val_mae", "status"],
            data=[[None, "PENDING_UPLOAD", None, None, None, "placeholder — replace with regression cv_folds.csv"]],
        ),
        report_dir / "diagnostics" / "classification" / "threshold_analysis.csv": pd.DataFrame(
            columns=["threshold", "f1", "precision", "recall", "balanced_accuracy", "status"],
            data=[[None, None, None, None, None, "placeholder — replace with classification threshold_analysis.csv"]],
        ),
        report_dir / "diagnostics" / "classification" / "reliability_table.csv": pd.DataFrame(
            columns=["bin", "mean_predicted", "observed_rate", "n", "status"],
            data=[[None, None, None, None, "placeholder — replace with classification reliability_table.csv"]],
        ),
        report_dir / "diagnostics" / "classification" / "permutation_importance.csv": pd.DataFrame(
            columns=["feature", "importance_mean", "importance_std", "status"],
            data=[["PENDING_UPLOAD", None, None, "placeholder — replace with classification permutation_importance.csv"]],
        ),
        report_dir / "diagnostics" / "classification" / "cv_folds.csv": pd.DataFrame(
            columns=["fold", "model", "val_roc_auc", "val_pr_auc", "val_f1", "status"],
            data=[[None, "PENDING_UPLOAD", None, None, None, "placeholder — replace with classification cv_folds.csv"]],
        ),
    }
    for path, df in placeholders.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Do not overwrite if user has already replaced a placeholder with real data
        if path.is_file():
            existing = pd.read_csv(path)
            if "status" not in existing.columns:
                continue
        df.to_csv(path, index=False)


def main() -> None:
    report_dir = default_report_dir()
    report_dir.mkdir(parents=True, exist_ok=True)
    build_dataset_profile(report_dir)
    build_classification_reports(report_dir)
    build_regression_reports(report_dir)
    build_clustering_reports(report_dir)
    build_ensemble_and_final_recommendation(report_dir)
    build_diagnostic_placeholders(report_dir)
    created = sorted(p.relative_to(PROJECT_ROOT).as_posix() for p in report_dir.rglob("*") if p.is_file())
    print(f"Generated {len(created)} curated report / placeholder files:")
    for item in created:
        print(f"  - {item}")


if __name__ == "__main__":
    main()
