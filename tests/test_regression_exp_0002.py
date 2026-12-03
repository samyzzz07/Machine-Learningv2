"""Unit tests for EXP-0002 (adding log1p(LeadTime) feature)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hotel_booking.regression.experiments.exp_0002_log_lead_time import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    SELECTED_MODELS,
    build_exp_0002_preprocessor,
    run_exp_0002,
)
from hotel_booking.regression.experiments.experiment_journal import (
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
)
from models.shared.preprocessing.regression import build_preprocessor, get_xy
from tests.test_regression_baseline_comparison import make_synthetic_cleaned_df


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def test_exp_0002_preprocessor_preserves_v1_and_appends_log1p_lead_time() -> None:
    df = make_synthetic_cleaned_df(60)
    X, _ = get_xy(df)

    v1_pre = build_preprocessor()
    exp_pre = build_exp_0002_preprocessor()

    X_v1 = _to_dense(v1_pre.fit_transform(X))
    X_exp = _to_dense(exp_pre.fit_transform(X))

    v1_names = list(v1_pre.get_feature_names_out())
    exp_names = list(exp_pre.get_feature_names_out())

    assert X_exp.shape == (X_v1.shape[0], X_v1.shape[1] + 1)
    assert exp_names[:-1] == v1_names
    assert exp_names[-1] == "log_lead_time__LogLeadTime"

    # Every V1 column (including original num__LeadTime) is completely unchanged.
    assert np.allclose(X_exp[:, :-1], X_v1)
    lead_idx = exp_names.index("num__LeadTime")
    assert np.allclose(X_exp[:, lead_idx], X["LeadTime"].to_numpy(dtype=float))
    assert np.allclose(X_exp[:, -1], np.log1p(X["LeadTime"].to_numpy(dtype=float)))


def test_exp_0002_rejects_negative_lead_time_in_fit_and_transform() -> None:
    df = make_synthetic_cleaned_df(40)
    X, _ = get_xy(df)

    bad_train = X.copy()
    bad_train.iloc[0, bad_train.columns.get_loc("LeadTime")] = -5
    with pytest.raises(ValueError, match="negative"):
        build_exp_0002_preprocessor().fit_transform(bad_train)

    fitted = build_exp_0002_preprocessor().fit(X)
    bad_val = X.iloc[:5].copy()
    bad_val.iloc[1, bad_val.columns.get_loc("LeadTime")] = -1
    with pytest.raises(ValueError, match="negative"):
        fitted.transform(bad_val)


def test_exp_0002_imputes_missing_lead_time_using_training_median_before_log1p() -> None:
    df = make_synthetic_cleaned_df(40)
    X, _ = get_xy(df)
    expected_median = float(X["LeadTime"].median())

    fitted = build_exp_0002_preprocessor().fit(X)
    val = X.iloc[:3].copy()
    val["LeadTime"] = val["LeadTime"].astype(float)
    val.iloc[0, val.columns.get_loc("LeadTime")] = np.nan

    transformed = _to_dense(fitted.transform(val))
    assert np.isfinite(transformed).all()
    assert np.isclose(transformed[0, -1], np.log1p(expected_median))


def test_run_exp_0002_logs_completed_record_and_keeps_test_set_untouched(tmp_path: Path) -> None:
    df = make_synthetic_cleaned_df(120)
    data_csv = tmp_path / "cleaned.csv"
    df.to_csv(data_csv, index=False)

    split_path = tmp_path / "train_test_split_v1.json"
    out_clean = tmp_path / "exp_clean"
    journal_dir = tmp_path / "journal"

    res_clean = run_exp_0002(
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

    snap = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0002.json").read_text("utf-8"))
    assert snap["experiment_id"] == "EXP-0002"
    assert snap["provenance"] == "recorded_automatically"
    assert snap["stage"] == "preprocessing"
    assert snap["status"] == "completed"
    assert snap["cv_protocol"]["test_set_evaluated"] is False
    assert {m["model"] for m in snap["models"]} == set(SELECTED_MODELS)
    for model_rec in snap["models"]:
        assert len(model_rec["fold_rmse"]) == 5
    assert len((journal_dir / JSONL_FILENAME).read_text("utf-8").splitlines()) == 1

    # Poison every held-out test row to prove test rows never enter CV or preprocessing.
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    test_idx = split_payload["test_indices"]
    poisoned_df = df.copy()
    poisoned_df.loc[test_idx, "ADR"] = 1_000_000.0
    poisoned_df.loc[test_idx, "LeadTime"] = -999  # would crash log1p if test rows were touched!
    poisoned_csv = tmp_path / "poisoned.csv"
    poisoned_df.to_csv(poisoned_csv, index=False)

    poisoned_split = tmp_path / "poisoned_split.json"
    split_copy = dict(split_payload)
    split_copy["dataset_sha256"] = None
    poisoned_split.write_text(json.dumps(split_copy), encoding="utf-8")

    res_poisoned = run_exp_0002(
        data_path=poisoned_csv,
        split_path=poisoned_split,
        output_dir=tmp_path / "exp_poisoned",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        register_in_journal=False,
    )

    clean_by_model = {m["model"]: m for m in res_clean["record"]["models"]}
    poison_by_model = {m["model"]: m for m in res_poisoned["record"]["models"]}
    for name in SELECTED_MODELS:
        assert np.allclose(clean_by_model[name]["fold_rmse"], poison_by_model[name]["fold_rmse"])
        assert np.allclose(clean_by_model[name]["fold_mae"], poison_by_model[name]["fold_mae"])
        assert np.allclose(clean_by_model[name]["fold_r2"], poison_by_model[name]["fold_r2"])
