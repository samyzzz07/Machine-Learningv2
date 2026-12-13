"""Focused unit tests for EXP-0006 (GroupKFold by exact 19-feature V1 profile)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost

from hotel_booking.regression.experiments.exp_0006_grouped_cv import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    build_and_verify_grouped_folds,
    compute_v1_feature_group_ids,
    run_exp_0006,
)
from hotel_booking.regression.experiments.experiment_journal import (
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
)
from models.shared.preprocessing.regression import get_xy
from tests.test_regression_baseline_comparison import make_synthetic_cleaned_df


def test_group_ids_match_identical_v1_profiles_handle_types_and_exclude_adr() -> None:
    df = make_synthetic_cleaned_df(40)
    # Create exact feature duplicates with conflicting ADR and equivalent Agent/numeric encodings.
    dup = df.iloc[:4].copy()
    dup["ADR"] = dup["ADR"] + 50.0  # conflicting target must NOT split group
    dup["Agent"] = dup["Agent"].astype(float)  # 9 vs 9.0 must map identically
    combined = pd.concat([df, dup], ignore_index=True)

    X, _ = get_xy(combined)
    group_ids = compute_v1_feature_group_ids(X)

    assert len(group_ids) == len(combined)
    for i in range(4):
        assert group_ids[i] == group_ids[len(df) + i]

    # Passing ADR column inside X must be rejected.
    with pytest.raises(ValueError, match="ADR"):
        compute_v1_feature_group_ids(X.assign(ADR=combined["ADR"]))


def test_build_and_verify_grouped_folds_enforces_disjoint_groups_and_full_coverage() -> None:
    df = make_synthetic_cleaned_df(60)
    # Inject repeated feature profiles so multiple multi-row groups exist.
    combined = pd.concat([df, df.iloc[:15].copy()], ignore_index=True)
    X, _ = get_xy(combined)

    folds, group_ids, verification = build_and_verify_grouped_folds(X, n_splits=5, seed=42)

    assert len(folds) == 5
    assert verification["zero_group_overlap_verified"] is True
    assert verification["exact_single_validation_coverage_verified"] is True
    assert verification["n_duplicate_feature_groups"] >= 15

    seen_val = []
    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        tr_g = set(group_ids[tr_idx].tolist())
        val_g = set(group_ids[val_idx].tolist())
        assert tr_g.isdisjoint(val_g)
        assert verification["folds"][fold_idx]["overlapping_groups"] == 0
        seen_val.extend(val_idx.tolist())
    assert sorted(seen_val) == list(range(len(X)))


def test_run_exp_0006_evaluates_five_configs_shares_folds_and_preserves_test_isolation(
    tmp_path: Path,
) -> None:
    base_df = make_synthetic_cleaned_df(100)
    # Add duplicate feature rows with mixed ADR values to exercise grouping thoroughly.
    dups = base_df.iloc[:20].copy()
    dups.iloc[:10, dups.columns.get_loc("ADR")] += 15.0
    df = pd.concat([base_df, dups], ignore_index=True)

    data_csv = tmp_path / "cleaned.csv"
    df.to_csv(data_csv, index=False)

    split_path = tmp_path / "train_test_split_v1.json"
    out_clean = tmp_path / "exp_clean"
    journal_dir = tmp_path / "journal"

    res_clean = run_exp_0006(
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

    snap = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0006.json").read_text("utf-8"))
    assert snap["experiment_id"] == "EXP-0006"
    assert snap["provenance"] == "recorded_automatically"
    assert snap["stage"] == "model_comparison"
    assert snap["status"] == "completed"
    assert snap["cv_protocol"]["splitter"] == "GroupKFold"
    assert snap["cv_protocol"]["test_set_evaluated"] is False
    assert snap["reproducibility"]["package_versions"]["xgboost"] == xgboost.__version__

    expected_models = {
        "XGBRegressor (V1)",
        "XGBRegressor (V1 + Derived)",
        "RandomForestRegressor (V1)",
        "RandomForestRegressor (V1 + Derived)",
        "Ridge (V1)",
    }
    assert {m["model"] for m in snap["models"]} == expected_models
    digests = {m["fold_assignment_digest"] for m in snap["models"]}
    assert len(digests) == 1  # All five configurations shared identical grouped folds.
    for m in snap["models"]:
        assert len(m["fold_rmse"]) == 5
        assert np.isfinite(m["fold_rmse"]).all()
        if m["base_model"] == "XGBRegressor":
            assert m["effective_hyperparameters"]["n_estimators"] == 100
    assert len((journal_dir / JSONL_FILENAME).read_text("utf-8").splitlines()) == 1

    # Poison held-out test rows to prove test rows never enter grouping, preprocessing, or CV.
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

    res_poisoned = run_exp_0006(
        data_path=poisoned_csv,
        split_path=poisoned_split,
        output_dir=tmp_path / "exp_poisoned",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        register_in_journal=False,
    )

    clean_by_label = {m["model"]: m for m in res_clean["record"]["models"]}
    poison_by_label = {m["model"]: m for m in res_poisoned["record"]["models"]}
    for label in expected_models:
        assert np.allclose(clean_by_label[label]["fold_rmse"], poison_by_label[label]["fold_rmse"])
        assert np.allclose(clean_by_label[label]["fold_mae"], poison_by_label[label]["fold_mae"])
        assert np.allclose(clean_by_label[label]["fold_r2"], poison_by_label[label]["fold_r2"])
