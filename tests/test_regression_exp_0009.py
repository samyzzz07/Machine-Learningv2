"""Focused unit tests for EXP-0009 (arrival-date calendar features)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost

from hotel_booking.regression.experiments.exp_0005_derived_features import (
    build_exp_0005_preprocessor,
)
from hotel_booking.regression.experiments.exp_0009_calendar_features import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    build_exp_0009_preprocessor,
    derive_calendar_features,
    prepare_exp_0009_inputs,
    run_exp_0009,
)
from hotel_booking.regression.experiments.experiment_journal import (
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
)
from models.shared.preprocessing.regression import FEATURES, FORBIDDEN, build_preprocessor
from tests.test_regression_baseline_comparison import make_synthetic_cleaned_df


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def test_calendar_derivation_exact_values_and_row_alignment() -> None:
    df = pd.DataFrame(
        {
            "date": [
                "2015-07-01",  # Wed, SQL week 27
                "2015-07-05",  # Sun, SQL week 28 (Jan 1 2015 was Thu)
                "2017-01-01",  # Sun, SQL week 1 (Jan 1 2017 was Sun)
                "2017-08-31",  # Thu, SQL week 35
            ]
        },
        index=[10, 25, 40, 99],
    )
    cal = derive_calendar_features(df)

    assert cal.index.equals(df.index)
    assert cal["ArrivalDateWeekNumber"].tolist() == [27, 28, 1, 35]
    assert cal["ArrivalDateDayOfMonth"].tolist() == [1, 5, 1, 31]
    assert cal["ArrivalDayOfWeek"].tolist() == ["Wednesday", "Sunday", "Sunday", "Thursday"]


def test_calendar_derivation_rejects_missing_and_malformed_dates() -> None:
    with pytest.raises(ValueError, match="missing"):
        derive_calendar_features(pd.DataFrame({"date": ["2015-07-01", None]}))
    with pytest.raises(ValueError):
        derive_calendar_features(pd.DataFrame({"date": ["01/07/2015"]}))
    with pytest.raises(ValueError, match="date"):
        derive_calendar_features(pd.DataFrame({"LeadTime": [10]}))


def test_exp_0009_preprocessor_preserves_v1_and_exp_0005_columns_unchanged() -> None:
    df = make_synthetic_cleaned_df(70)
    X_v1, X_with_date, _y = prepare_exp_0009_inputs(df)

    # Confirm shared V1 definitions remain untouched.
    assert len(FEATURES) == 19
    assert "ArrivalDateWeekNumber" in FORBIDDEN
    assert "ArrivalDateDayOfMonth" in FORBIDDEN
    assert "date" not in X_v1.columns

    v1_pre = build_preprocessor()
    exp05_pre = build_exp_0005_preprocessor()
    exp09_pre = build_exp_0009_preprocessor()

    X_v1_out = _to_dense(v1_pre.fit_transform(X_v1))
    X_05_out = _to_dense(exp05_pre.fit_transform(X_v1))
    X_09_out = _to_dense(exp09_pre.fit_transform(X_with_date))
    names09 = list(exp09_pre.get_feature_names_out())

    # First N_v1 columns match V1; first N_05 columns match EXP-0005 bit-for-bit.
    assert np.allclose(X_09_out[:, : X_v1_out.shape[1]], X_v1_out)
    assert np.allclose(X_09_out[:, : X_05_out.shape[1]], X_05_out)
    assert "cal_num__ArrivalDateWeekNumber" in names09
    assert "cal_num__ArrivalDateDayOfMonth" in names09
    assert any(n.startswith("cal_dow__ArrivalDayOfWeek_") for n in names09)
    assert np.isfinite(X_09_out).all()


def test_run_exp_0009_preserves_v1_groups_logs_journal_and_keeps_test_set_untouched(
    tmp_path: Path,
) -> None:
    df = make_synthetic_cleaned_df(120)
    data_csv = tmp_path / "cleaned.csv"
    df.to_csv(data_csv, index=False)
    data_bytes_before = data_csv.read_bytes()

    split_path = tmp_path / "train_test_split_v1.json"
    out_clean = tmp_path / "exp_clean"
    journal_dir = tmp_path / "journal"

    res_clean = run_exp_0009(
        data_path=data_csv,
        split_path=split_path,
        output_dir=out_clean,
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        register_in_journal=True,
    )

    assert data_csv.read_bytes() == data_bytes_before
    assert (out_clean / EXP_CSV_FILENAME).is_file()
    assert (out_clean / EXP_JSON_FILENAME).is_file()
    assert (out_clean / EXP_MD_FILENAME).is_file()

    snap = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0009.json").read_text("utf-8"))
    assert snap["experiment_id"] == "EXP-0009"
    assert snap["provenance"] == "recorded_automatically"
    assert snap["stage"] == "preprocessing"
    assert snap["status"] == "completed"
    assert snap["cv_protocol"]["splitter"] == "GroupKFold"
    assert snap["cv_protocol"]["test_set_evaluated"] is False
    assert snap["reproducibility"]["package_versions"]["xgboost"] == xgboost.__version__
    assert {m["model"] for m in snap["models"]} == {
        "XGBRegressor (V1 + Derived)",
        "XGBRegressor (V1 + Derived + Calendar)",
        "RandomForestRegressor (V1 + Derived)",
        "RandomForestRegressor (V1 + Derived + Calendar)",
    }
    digests = {m["fold_assignment_digest"] for m in snap["models"]}
    assert len(digests) == 1
    for m in snap["models"]:
        assert len(m["fold_rmse"]) == 5
        assert len(m["fold_mse"]) == 5
        assert np.isclose(m["cv_mse_mean"], float(np.mean(m["fold_mse"])))
    assert len((journal_dir / JSONL_FILENAME).read_text("utf-8").splitlines()) == 1

    # Poison held-out test rows (including invalid date-like extremes) to verify zero test access.
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    test_idx = split_payload["test_indices"]
    poisoned_df = df.copy()
    poisoned_df.loc[test_idx, "ADR"] = 1_000_000.0
    poisoned_df.loc[test_idx, "date"] = "2099-12-31"
    poisoned_df.loc[test_idx, "LeadTime"] = 999_999
    poisoned_csv = tmp_path / "poisoned.csv"
    poisoned_df.to_csv(poisoned_csv, index=False)

    poisoned_split = tmp_path / "poisoned_split.json"
    split_copy = dict(split_payload)
    split_copy["dataset_sha256"] = None
    poisoned_split.write_text(json.dumps(split_copy), encoding="utf-8")

    res_poisoned = run_exp_0009(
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
    for label in clean_by_label:
        assert np.allclose(clean_by_label[label]["fold_rmse"], poison_by_label[label]["fold_rmse"])
        assert np.allclose(clean_by_label[label]["fold_mse"], poison_by_label[label]["fold_mse"])
        assert np.allclose(clean_by_label[label]["fold_mae"], poison_by_label[label]["fold_mae"])
        assert np.allclose(clean_by_label[label]["fold_r2"], poison_by_label[label]["fold_r2"])
