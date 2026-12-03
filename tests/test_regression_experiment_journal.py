"""Unit tests for the immutable ADR regression experiment journal."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import pytest

from hotel_booking.regression.experiments.experiment_journal import (
    CSV_FILENAME,
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
    MD_FILENAME,
    register_baseline_v1_from_artifacts,
    register_experiment,
    register_failed_experiment,
)


def _sample_model(name: str = "Ridge", rmse: float = 22.5) -> dict[str, Any]:
    return {
        "model": name,
        "estimator_class": name,
        "estimator_params": {"alpha": 1.0},
        "cv_rmse_mean": rmse,
        "cv_rmse_std": 0.25,
        "cv_mae_mean": 15.2,
        "cv_mae_std": 0.18,
        "cv_r2_mean": 0.712,
        "cv_r2_std": 0.009,
        "fit_time_mean_s": 0.65,
        "total_cv_time_s": 3.5,
        "fold_rmse": [rmse - 0.2, rmse, rmse + 0.2],
        "fold_mae": [15.0, 15.2, 15.4],
        "fold_r2": [0.71, 0.712, 0.714],
        "fold_fit_time_s": [0.6, 0.65, 0.7],
    }


def _sample_record(
    exp_id: str = "EXP-0001",
    *,
    status: str = "completed",
    stage: str = "preprocessing",
    provenance: str = "recorded_automatically",
    models: list[dict[str, Any]] | None = None,
    test_evaluated: bool = False,
) -> dict[str, Any]:
    return {
        "experiment_id": exp_id,
        "timestamp": "2026-12-01T21:00:00",
        "provenance": provenance,
        "stage": stage,
        "status": status,
        "hypothesis": "Scaling numeric features improves Ridge CV RMSE.",
        "changes": ["Enable scale_numeric=True"],
        "fixed_conditions": ["Same 5-fold CV on 80% training split"],
        "preprocessing_settings": {"version": "v1_scaled", "scale_numeric": True},
        "split_metadata": {"n_train": 100, "n_test": 25, "random_state": 42},
        "cv_protocol": {
            "splitter": "KFold",
            "n_splits": 5,
            "test_set_evaluated": test_evaluated,
        },
        "reproducibility": {
            "git_commit": "06f412e",
            "git_commit_short": "06f412e",
            "git_branch": "regression-experiment",
            "git_dirty": False,
            "dataset_sha256": "abc123",
            "split_sha256": "def456",
            "python_version": "3.15.2",
        },
        "models": (
            models
            if models is not None
            else [_sample_model("Ridge", 21.8), _sample_model("RandomForestRegressor", 18.7)]
        ),
        "error": None,
        "decision": "Pending promotion review",
        "reasoning": "Recorded valid 5-fold CV metrics for comparison.",
        "artifacts": {"results_csv": "outputs/results/regression/exp.csv"},
    }


def test_unique_ids_and_immutability_preserve_prior_records(tmp_path: Path) -> None:
    journal_dir = tmp_path / "journal"
    paths1 = register_experiment(
        _sample_record("EXP-0001", status="reference"),
        journal_dir=journal_dir,
    )

    snap_before = paths1["snapshot_json"].read_bytes()
    jsonl_before = paths1["registry_jsonl"].read_bytes()
    csv_before = paths1["registry_csv"].read_bytes()
    md_before = paths1["journal_md"].read_bytes()

    with pytest.raises(FileExistsError, match="already registered"):
        register_experiment(_sample_record("EXP-0001", status="accepted"), journal_dir=journal_dir)

    assert paths1["snapshot_json"].read_bytes() == snap_before
    assert paths1["registry_jsonl"].read_bytes() == jsonl_before
    assert paths1["registry_csv"].read_bytes() == csv_before
    assert paths1["journal_md"].read_bytes() == md_before


def test_statuses_and_csv_per_model_granularity_and_preservation(tmp_path: Path) -> None:
    journal_dir = tmp_path / "journal"
    register_experiment(_sample_record("EXP-0001", status="reference"), journal_dir=journal_dir)
    register_experiment(_sample_record("EXP-0002", status="completed"), journal_dir=journal_dir)
    register_experiment(_sample_record("EXP-0003", status="rejected"), journal_dir=journal_dir)
    register_experiment(_sample_record("EXP-0004", status="accepted"), journal_dir=journal_dir)
    register_failed_experiment(
        experiment_id="EXP-0005",
        stage="model_comparison",
        hypothesis="Test HistGradientBoosting on sparse V1 output.",
        error_type="TypeError",
        error_message="Sparse data was passed, but dense data is required.",
        reproducibility={"git_commit": "06f412e", "git_dirty": True},
        journal_dir=journal_dir,
    )

    jsonl_lines = (journal_dir / JSONL_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 5
    parsed = [json.loads(line) for line in jsonl_lines]
    assert [item["status"] for item in parsed] == [
        "reference",
        "completed",
        "rejected",
        "accepted",
        "failed",
    ]
    # A completed run stays 'completed' and is never auto-promoted to 'accepted'.
    assert parsed[1]["status"] == "completed"
    # Fold scores are preserved in the canonical snapshot.
    snap2 = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0002.json").read_text("utf-8"))
    assert snap2["models"][0]["fold_rmse"] == [21.6, 21.8, 22.0]

    # CSV has 1 row per (experiment_id, model), plus 1 row for the failed experiment.
    with (journal_dir / CSV_FILENAME).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 * 2 + 1
    failed_row = rows[-1]
    assert failed_row["experiment_id"] == "EXP-0005"
    assert failed_row["status"] == "failed"
    assert failed_row["model"] == ""
    assert failed_row["cv_rmse_mean"] == ""
    assert failed_row["error_type"] == "TypeError"

    md_text = (journal_dir / MD_FILENAME).read_text(encoding="utf-8")
    for exp_id in ("EXP-0001", "EXP-0002", "EXP-0003", "EXP-0004", "EXP-0005"):
        assert f"## {exp_id} —" in md_text
    assert "Sparse data was passed, but dense data is required." in md_text


def test_metric_validation_and_no_partial_snapshot_on_failure(tmp_path: Path) -> None:
    journal_dir = tmp_path / "journal"

    # Non-finite summary metric rejected with zero files created.
    bad_nan = _sample_record("EXP-NAN", models=[_sample_model("Ridge", math.nan)])
    with pytest.raises(ValueError):
        register_experiment(bad_nan, journal_dir=journal_dir)
    assert not (journal_dir / EXPERIMENTS_SUBDIR / "EXP-NAN.json").exists()

    # Non-finite fold score rejected with zero files created.
    bad_fold_model = _sample_model("Ridge", 22.0)
    bad_fold_model["fold_rmse"] = [21.9, math.inf, 22.1]
    bad_fold = _sample_record("EXP-INF", models=[bad_fold_model])
    with pytest.raises(ValueError):
        register_experiment(bad_fold, journal_dir=journal_dir)
    assert not (journal_dir / EXPERIMENTS_SUBDIR / "EXP-INF.json").exists()

    # Unserializable field fails before creating any snapshot file.
    bad_obj = _sample_record("EXP-BADOBJ")
    bad_obj["preprocessing_settings"]["bad"] = object()
    with pytest.raises(TypeError):
        register_experiment(bad_obj, journal_dir=journal_dir)
    assert not (journal_dir / EXPERIMENTS_SUBDIR / "EXP-BADOBJ.json").exists()


def test_test_set_guardrail_blocks_early_test_evaluation_and_allows_final(tmp_path: Path) -> None:
    journal_dir = tmp_path / "journal"

    blocked = _sample_record("EXP-LEAK", stage="preprocessing", test_evaluated=True)
    with pytest.raises(ValueError, match="Test-set guardrail"):
        register_experiment(blocked, journal_dir=journal_dir)
    assert not (journal_dir / EXPERIMENTS_SUBDIR / "EXP-LEAK.json").exists()

    sneaky_model = _sample_model("Ridge", 22.0)
    sneaky_model["test_rmse"] = 21.5
    blocked2 = _sample_record("EXP-LEAK2", stage="model_comparison", models=[sneaky_model])
    with pytest.raises(ValueError, match="Test-set guardrail"):
        register_experiment(blocked2, journal_dir=journal_dir)

    final_model = _sample_model("RandomForestRegressor", 18.7)
    final_model["test_rmse"] = 18.5
    final_rec = _sample_record(
        "EXP-FINAL",
        stage="final_test_evaluation",
        status="completed",
        models=[final_model],
        test_evaluated=True,
    )
    paths = register_experiment(final_rec, journal_dir=journal_dir)
    assert paths["snapshot_json"].is_file()


def test_recover_baseline_v1_preserves_artifacts_and_marks_provenance(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True)

    split_path = results_dir / "train_test_split_v1.json"
    split_payload = {
        "created_at": "2026-12-01T20:46:30",
        "dataset_path": "data/processed/H2_cleaned.csv",
        "dataset_sha256": "deadbeef",
        "n_rows": 53050,
        "n_train": 42440,
        "n_test": 10610,
        "test_size": 0.2,
        "random_state": 42,
        "stratify": "ADR == 0",
        "train_indices": [0, 1],
        "test_indices": [2],
    }
    split_path.write_text(json.dumps(split_payload), encoding="utf-8")

    baseline_json = results_dir / "baseline_v1_cv_results.json"
    baseline_payload = {
        "created_at": "2026-12-01T20:55:33",
        "preprocessing_version": "v1",
        "preprocessing_defaults": {"scale_numeric": False, "min_frequency": 10},
        "target": "ADR",
        "n_input_features": 19,
        "features": ["LeadTime"],
        "dataset_path": "data/processed/H2_cleaned.csv",
        "cv_protocol": {"splitter": "KFold", "n_splits": 5, "test_set_evaluated": False},
        "summary": [
            {
                "model": "RandomForestRegressor",
                "cv_rmse_mean": 18.71,
                "cv_rmse_std": 0.28,
                "cv_mae_mean": 10.63,
                "cv_mae_std": 0.18,
                "cv_r2_mean": 0.8019,
                "cv_r2_std": 0.0089,
                "fit_time_mean_s": 93.52,
                "total_cv_time_s": 469.09,
            }
        ],
        "fold_details": {
            "RandomForestRegressor": {
                "estimator_class": "RandomForestRegressor",
                "estimator_params": {"n_estimators": 100},
                "fold_rmse": [18.5, 18.9],
                "fold_mae": [10.5, 10.7],
                "fold_r2": [0.80, 0.804],
                "fold_fit_time_s": [90.0, 97.0],
            }
        },
    }
    baseline_json.write_text(json.dumps(baseline_payload), encoding="utf-8")
    (figures_dir / "cv_rmse_comparison.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    before_json = baseline_json.read_bytes()
    before_split = split_path.read_bytes()

    journal_dir = tmp_path / "docs_journal"
    paths = register_baseline_v1_from_artifacts(
        experiment_id="EXP-0001",
        results_dir=results_dir,
        journal_dir=journal_dir,
    )

    assert baseline_json.read_bytes() == before_json
    assert split_path.read_bytes() == before_split

    snap = json.loads(paths["snapshot_json"].read_text(encoding="utf-8"))
    assert snap["provenance"] == "recovered_from_artifacts"
    assert snap["status"] == "reference"
    assert snap["timestamp"] == "2026-12-01T20:55:33"
    assert snap["reproducibility"]["python_version"] is None
    assert snap["reproducibility"]["package_versions"] is None
    assert snap["reproducibility"]["dataset_sha256"] == "deadbeef"
    assert snap["models"][0]["fold_rmse"] == [18.5, 18.9]
    assert len(snap["artifacts"]["figures"]) == 1
