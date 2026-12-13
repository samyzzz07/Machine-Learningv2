"""Focused tests for EXP-0003 (untuned XGBRegressor baseline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost

from hotel_booking.regression.experiments.exp_0003_xgboost_baseline import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    MODEL_NAME,
    build_xgboost_baseline,
    run_exp_0003,
)
from hotel_booking.regression.experiments.experiment_journal import (
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
)
from tests.test_regression_baseline_comparison import make_synthetic_cleaned_df


def test_build_xgboost_baseline_uses_expected_untuned_configuration() -> None:
    model = build_xgboost_baseline(seed=42)
    params = model.get_params()
    assert params["objective"] == "reg:squarederror"
    assert params["tree_method"] == "hist"
    assert params["random_state"] == 42
    assert params["n_jobs"] == -1


def test_run_exp_0003_logs_completed_record_and_keeps_test_set_untouched(tmp_path: Path) -> None:
    df = make_synthetic_cleaned_df(120)
    data_csv = tmp_path / "cleaned.csv"
    df.to_csv(data_csv, index=False)

    split_path = tmp_path / "train_test_split_v1.json"
    out_clean = tmp_path / "exp_clean"
    journal_dir = tmp_path / "journal"

    res_clean = run_exp_0003(
        data_path=data_csv,
        split_path=split_path,
        output_dir=out_clean,
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        register_in_journal=True,
    )

    assert (out_clean / EXP_CSV_FILENAME).is_file()
    assert (out_clean / EXP_JSON_FILENAME).is_file()
    assert (out_clean / EXP_MD_FILENAME).is_file()

    snap = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0003.json").read_text("utf-8"))
    assert snap["experiment_id"] == "EXP-0003"
    assert snap["provenance"] == "recorded_automatically"
    assert snap["stage"] == "model_comparison"
    assert snap["status"] == "completed"
    assert snap["cv_protocol"]["test_set_evaluated"] is False
    assert snap["reproducibility"]["package_versions"]["xgboost"] == xgboost.__version__
    assert len(snap["models"]) == 1
    model_rec = snap["models"][0]
    assert model_rec["model"] == MODEL_NAME
    eff = model_rec["effective_hyperparameters"]
    assert eff["n_estimators"] == 100
    assert eff["max_depth"] == 6
    assert np.isclose(eff["learning_rate"], 0.3)
    assert eff["reg_lambda"] == 1.0
    assert eff["subsample"] == 1.0
    assert eff["colsample_bytree"] == 1.0
    assert eff["tree_method"] == "hist"
    assert len(model_rec["fold_rmse"]) == 5
    assert np.isfinite(model_rec["fold_rmse"]).all()
    assert len((journal_dir / JSONL_FILENAME).read_text("utf-8").splitlines()) == 1

    # Poison every held-out test row to prove test rows never enter CV or preprocessing.
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    test_idx = split_payload["test_indices"]
    poisoned_df = df.copy()
    poisoned_df.loc[test_idx, "ADR"] = 1_000_000.0
    poisoned_df.loc[test_idx, "LeadTime"] = 999_999
    poisoned_df.loc[test_idx, "Country"] = "TEST_ONLY_COUNTRY"
    poisoned_csv = tmp_path / "poisoned.csv"
    poisoned_df.to_csv(poisoned_csv, index=False)

    poisoned_split = tmp_path / "poisoned_split.json"
    split_copy = dict(split_payload)
    split_copy["dataset_sha256"] = None
    poisoned_split.write_text(json.dumps(split_copy), encoding="utf-8")

    res_poisoned = run_exp_0003(
        data_path=poisoned_csv,
        split_path=poisoned_split,
        output_dir=tmp_path / "exp_poisoned",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        register_in_journal=False,
    )

    clean_m = res_clean["record"]["models"][0]
    poison_m = res_poisoned["record"]["models"][0]
    assert np.allclose(clean_m["fold_rmse"], poison_m["fold_rmse"])
    assert np.allclose(clean_m["fold_mae"], poison_m["fold_mae"])
    assert np.allclose(clean_m["fold_r2"], poison_m["fold_r2"])
