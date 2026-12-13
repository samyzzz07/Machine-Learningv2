"""Focused unit tests for EXP-0011 (controlled cyclic week encoding experiment)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from hotel_booking.regression.experiments.exp_0006_grouped_cv import (
    build_and_verify_grouped_folds,
)
from hotel_booking.regression.experiments.exp_0009_calendar_features import (
    build_exp_0009_preprocessor,
    prepare_exp_0009_inputs,
)
from hotel_booking.regression.experiments.exp_0010_model_comparison import (
    EXPECTED_FOLD_DIGEST,
    TABULAR_CATEGORICAL_COLUMNS,
    CatBoostTabularPreprocessor,
)
from hotel_booking.regression.experiments.exp_0011_cyclic_week_encoding import (
    CONDITION_A,
    CONDITION_B,
    CONDITION_C,
    CONDITION_ORDER,
    MODEL_ORDER,
    WEEK_CYCLE_PERIOD,
    build_exp_0011_catboost_preprocessor,
    build_exp_0011_sparse_preprocessor,
    compute_cyclic_week_features,
    derive_calendar_with_cyclic_week,
    run_exp_0011,
)
from models.shared.preprocessing.regression import CLEANED_PATH
from tests.test_regression_exp_0010 import _synthetic_hotel_df


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _fast_estimators(seed: int = 42) -> dict[str, object]:
    return {
        "XGBRegressor": XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=12,
            max_depth=4,
            random_state=seed,
            n_jobs=1,
        ),
        "CatBoostRegressor": CatBoostRegressor(
            loss_function="RMSE",
            iterations=15,
            depth=4,
            cat_features=list(TABULAR_CATEGORICAL_COLUMNS),
            random_seed=seed,
            thread_count=1,
            allow_writing_files=False,
            verbose=0,
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=12,
            max_depth=6,
            random_state=seed,
            n_jobs=1,
        ),
    }


def test_cyclic_week_math_boundary_behavior_and_validation() -> None:
    all_weeks = np.arange(1, WEEK_CYCLE_PERIOD + 1)
    sin_a, cos_a = compute_cyclic_week_features(all_weeks)
    sin_b, cos_b = compute_cyclic_week_features(all_weeks)

    # Deterministic, finite, unit-circle norm, and unique coordinates for all 53 weeks.
    assert np.array_equal(sin_a, sin_b)
    assert np.array_equal(cos_a, cos_b)
    assert np.isfinite(sin_a).all() and np.isfinite(cos_a).all()
    assert np.allclose(sin_a**2 + cos_a**2, 1.0, atol=1e-12)
    coords = {(round(float(s), 10), round(float(c), 10)) for s, c in zip(sin_a, cos_a, strict=True)}
    assert len(coords) == 53

    # Exact week 1, week 52, and week 53 boundary geometry.
    assert np.isclose(sin_a[0], 0.0, atol=1e-12)
    assert np.isclose(cos_a[0], 1.0, atol=1e-12)
    # Week 53 sits exactly one step before week 1 and does NOT collide with week 1.
    step_angle = 2.0 * np.pi / 53.0
    assert np.isclose(sin_a[52], -np.sin(step_angle), atol=1e-12)
    assert np.isclose(cos_a[52], np.cos(step_angle), atol=1e-12)
    dist_53_to_1 = np.hypot(sin_a[52] - sin_a[0], cos_a[52] - cos_a[0])
    dist_52_to_53 = np.hypot(sin_a[51] - sin_a[52], cos_a[51] - cos_a[52])
    dist_52_to_1 = np.hypot(sin_a[51] - sin_a[0], cos_a[51] - cos_a[0])
    assert np.isclose(dist_53_to_1, dist_52_to_53, atol=1e-12)
    assert dist_53_to_1 < dist_52_to_1

    # Calendar year-end boundary dates (2015-12-31 -> wk 53, 2016-01-01 -> wk 1, etc.).
    boundary_df = pd.DataFrame(
        {"date": ["2015-12-31", "2016-01-01", "2016-12-31", "2017-01-01"]}
    )
    cal = derive_calendar_with_cyclic_week(boundary_df)
    assert list(cal["ArrivalDateWeekNumber"]) == [53, 1, 53, 1]
    assert np.isclose(cal.loc[0, "ArrivalWeekSin"], -np.sin(step_angle), atol=1e-12)
    assert np.isclose(cal.loc[1, "ArrivalWeekSin"], 0.0, atol=1e-12)
    assert np.isclose(cal.loc[1, "ArrivalWeekCos"], 1.0, atol=1e-12)

    # Invalid inputs rejected loudly.
    for bad in ([0], [54], [np.nan], [12.5]):
        with pytest.raises(ValueError):
            compute_cyclic_week_features(bad)


def test_conditions_a_b_c_feature_inclusion_exclusion_and_fold_imputation() -> None:
    df = _synthetic_hotel_df(n_rows=100, seed=13)
    _X_v1, X_cal, _y = prepare_exp_0009_inputs(df)
    X_tr = X_cal.iloc[:80].copy().reset_index(drop=True)
    X_val = X_cal.iloc[80:].copy().reset_index(drop=True)
    X_val.loc[0, "Children"] = np.nan

    # --- Sparse OHE preprocessors (XGBoost / Random Forest) ---
    sp_a = build_exp_0011_sparse_preprocessor(CONDITION_A).fit(X_tr)
    sp_b = build_exp_0011_sparse_preprocessor(CONDITION_B).fit(X_tr)
    sp_c = build_exp_0011_sparse_preprocessor(CONDITION_C).fit(X_tr)
    exp09 = build_exp_0009_preprocessor().fit(X_tr)

    names_a = list(sp_a.get_feature_names_out())
    names_b = list(sp_b.get_feature_names_out())
    names_c = list(sp_c.get_feature_names_out())

    assert names_a == list(exp09.get_feature_names_out())
    assert np.allclose(_to_dense(sp_a.transform(X_val)), _to_dense(exp09.transform(X_val)))

    # Condition A: raw week present, cyclic absent.
    assert "cal_num__ArrivalDateWeekNumber" in names_a
    assert "cal_num__ArrivalWeekSin" not in names_a
    assert "cal_num__ArrivalWeekCos" not in names_a

    # Condition B: raw week strictly excluded, cyclic present (+1 net column vs A).
    assert "cal_num__ArrivalDateWeekNumber" not in names_b
    assert "cal_num__ArrivalWeekSin" in names_b
    assert "cal_num__ArrivalWeekCos" in names_b
    assert len(names_b) == len(names_a) + 1

    # Condition C: raw week AND cyclic both present (+2 net columns vs A).
    assert "cal_num__ArrivalDateWeekNumber" in names_c
    assert "cal_num__ArrivalWeekSin" in names_c
    assert "cal_num__ArrivalWeekCos" in names_c
    assert len(names_c) == len(names_a) + 2

    # --- CatBoost preprocessors ---
    cb_a = build_exp_0011_catboost_preprocessor(CONDITION_A).fit(X_tr)
    cb_b = build_exp_0011_catboost_preprocessor(CONDITION_B).fit(X_tr)
    cb_c = build_exp_0011_catboost_preprocessor(CONDITION_C).fit(X_tr)
    cb_10 = CatBoostTabularPreprocessor().fit(X_tr)

    df_a = cb_a.transform(X_val)
    df_b = cb_b.transform(X_val)
    df_c = cb_c.transform(X_val)
    df_10 = cb_10.transform(X_val)

    assert list(df_a.columns) == list(df_10.columns)
    assert df_a.equals(df_10)

    assert "ArrivalDateWeekNumber" in df_a.columns
    assert "ArrivalWeekSin" not in df_a.columns and "ArrivalWeekCos" not in df_a.columns

    assert "ArrivalDateWeekNumber" not in df_b.columns
    assert "ArrivalWeekSin" in df_b.columns and "ArrivalWeekCos" in df_b.columns
    assert len(df_b.columns) == len(df_a.columns) + 1

    assert "ArrivalDateWeekNumber" in df_c.columns
    assert "ArrivalWeekSin" in df_c.columns and "ArrivalWeekCos" in df_c.columns
    assert len(df_c.columns) == len(df_a.columns) + 2

    # Exact cyclic values match between sparse and CatBoost preprocessors.
    val_c_dense = _to_dense(sp_c.transform(X_val))
    sin_idx = names_c.index("cal_num__ArrivalWeekSin")
    cos_idx = names_c.index("cal_num__ArrivalWeekCos")
    assert np.allclose(val_c_dense[:, sin_idx], df_c["ArrivalWeekSin"].to_numpy(dtype=float))
    assert np.allclose(val_c_dense[:, cos_idx], df_c["ArrivalWeekCos"].to_numpy(dtype=float))

    # Fold-local median imputation check on Children.
    expected_med = float(X_tr["Children"].median())
    assert df_b.loc[0, "Children"] == expected_med
    assert df_c.loc[0, "Children"] == expected_med


def test_run_exp_0011_folds_reproducibility_journal_and_zero_test_access(tmp_path: Path) -> None:
    # Snapshot hashes of locked EXP-0001..EXP-0010 files before running synthetic experiment.
    real_exp_dir = Path("docs/regression_journal/experiments")
    locked_before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(real_exp_dir.glob("EXP-00*.json"))
        if p.stem <= "EXP-0010"
    }

    df = _synthetic_hotel_df(n_rows=140, seed=23)
    data_csv = tmp_path / "synthetic.csv"
    df.to_csv(data_csv, index=False)
    split_path = tmp_path / "split.json"
    journal_dir = tmp_path / "journal"

    res1 = run_exp_0011(
        data_path=data_csv,
        split_path=split_path,
        output_dir=tmp_path / "exp_run1",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        estimators=_fast_estimators(seed=42),
        expected_fold_digest=None,
        register_in_journal=True,
    )

    rec1 = res1["record"]
    assert rec1["experiment_id"] == "EXP-0011"
    assert rec1["stage"] == "preprocessing"
    assert rec1["status"] == "completed"
    assert rec1["cv_protocol"]["test_set_evaluated"] is False
    assert rec1["cv_protocol"]["fold_verification"]["zero_group_overlap_verified"] is True
    assert rec1["cv_protocol"]["fold_verification"]["exact_single_validation_coverage_verified"]
    assert len(rec1["models"]) == len(MODEL_ORDER) * len(CONDITION_ORDER)

    digests = {m["fold_assignment_digest"] for m in rec1["models"]}
    assert len(digests) == 1
    for m in rec1["models"]:
        assert len(m["fold_rmse"]) == 5
        assert len(m["fold_mse"]) == 5
        assert len(m["fold_mae"]) == 5
        assert len(m["fold_r2"]) == 5
        assert np.isfinite(m["cv_rmse_mean"]) and m["cv_rmse_mean"] > 0.0
        assert np.isclose(m["cv_mse_mean"], float(np.mean(m["fold_mse"])))
        assert np.isclose(m["cv_mse_std"], float(np.std(m["fold_mse"])))

    # Reproducibility check with identical seed.
    res2 = run_exp_0011(
        data_path=data_csv,
        split_path=split_path,
        output_dir=tmp_path / "exp_run2",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        estimators=_fast_estimators(seed=42),
        expected_fold_digest=rec1["cv_protocol"]["fold_verification"]["fold_assignment_digest"],
        register_in_journal=False,
    )
    by_label_1 = {m["model"]: m for m in rec1["models"]}
    by_label_2 = {m["model"]: m for m in res2["record"]["models"]}
    for label in by_label_1:
        assert np.allclose(by_label_1[label]["fold_rmse"], by_label_2[label]["fold_rmse"])
        assert np.allclose(by_label_1[label]["fold_mae"], by_label_2[label]["fold_mae"])

    # Poison held-out test rows to prove zero held-out test access.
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

    res_poisoned = run_exp_0011(
        data_path=poisoned_csv,
        split_path=poisoned_split,
        output_dir=tmp_path / "exp_poisoned",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        estimators=_fast_estimators(seed=42),
        expected_fold_digest=rec1["cv_protocol"]["fold_verification"]["fold_assignment_digest"],
        register_in_journal=False,
    )
    by_label_p = {m["model"]: m for m in res_poisoned["record"]["models"]}
    for label in by_label_1:
        assert np.allclose(by_label_1[label]["fold_rmse"], by_label_p[label]["fold_rmse"])
        assert np.allclose(by_label_1[label]["fold_mse"], by_label_p[label]["fold_mse"])
        assert np.allclose(by_label_1[label]["fold_mae"], by_label_p[label]["fold_mae"])
        assert np.allclose(by_label_1[label]["fold_r2"], by_label_p[label]["fold_r2"])

    # Verify locked EXP-0001..EXP-0010 snapshots remained untouched.
    locked_after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(real_exp_dir.glob("EXP-00*.json"))
        if p.stem <= "EXP-0010"
    }
    assert locked_after == locked_before


def test_locked_training_split_digest_and_week_53_presence() -> None:
    split_path = Path("outputs/results/regression/train_test_split_v1.json")
    if not CLEANED_PATH.is_file() or not split_path.is_file():
        pytest.skip("Cleaned dataset or locked split not present.")

    df = pd.read_csv(CLEANED_PATH)
    split_info = json.loads(split_path.read_text(encoding="utf-8"))
    train_df = df.iloc[split_info["train_indices"]].copy()
    X_v1, _X_cal, _y = prepare_exp_0009_inputs(train_df)
    folds, _gids, verification = build_and_verify_grouped_folds(
        X_v1.reset_index(drop=True), n_splits=5, seed=42
    )
    assert len(folds) == 5
    assert verification["fold_assignment_digest"] == EXPECTED_FOLD_DIGEST
    assert verification["zero_group_overlap_verified"] is True
    assert verification["exact_single_validation_coverage_verified"] is True

    cal = derive_calendar_with_cyclic_week(train_df[["date"]])
    assert int(cal["ArrivalDateWeekNumber"].min()) == 1
    assert int(cal["ArrivalDateWeekNumber"].max()) == 53
    assert int((cal["ArrivalDateWeekNumber"] == 53).sum()) > 0
    assert np.isfinite(cal["ArrivalWeekSin"]).all()
    assert np.isfinite(cal["ArrivalWeekCos"]).all()
