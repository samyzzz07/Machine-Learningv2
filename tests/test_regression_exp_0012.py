"""Focused unit tests for EXP-0012 (ExtraTreesRegressor benchmark)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor

from hotel_booking.regression.experiments.exp_0006_grouped_cv import (
    build_and_verify_grouped_folds,
)
from hotel_booking.regression.experiments.exp_0009_calendar_features import (
    build_exp_0009_preprocessor,
    prepare_exp_0009_inputs,
)
from hotel_booking.regression.experiments.exp_0010_model_comparison import (
    EXPECTED_FOLD_DIGEST,
)
from hotel_booking.regression.experiments.exp_0012_extra_trees_benchmark import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    MODEL_LABEL,
    build_extra_trees_baseline,
    run_exp_0012,
)
from hotel_booking.regression.experiments.experiment_journal import (
    CSV_FILENAME,
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
    MD_FILENAME,
)
from models.shared.preprocessing.regression import CLEANED_PATH
from tests.test_regression_exp_0010 import _synthetic_hotel_df


def test_build_extra_trees_baseline_configuration() -> None:
    et = build_extra_trees_baseline(seed=42)
    params = et.get_params()
    assert isinstance(et, ExtraTreesRegressor)
    assert params["random_state"] == 42
    assert params["n_jobs"] == -1
    assert params["n_estimators"] == 100
    assert params["criterion"] == "squared_error"
    assert params["max_depth"] is None
    assert params["min_samples_split"] == 2
    assert params["min_samples_leaf"] == 1
    assert params["max_features"] == 1.0
    assert params["bootstrap"] is False


def test_fold_local_preprocessing_handles_missing_and_unseen_without_leakage() -> None:
    df = _synthetic_hotel_df(n_rows=100, seed=31)
    _X_v1, X_cal, _y = prepare_exp_0009_inputs(df)
    X_tr = X_cal.iloc[:80].copy().reset_index(drop=True)
    X_val = X_cal.iloc[80:].copy().reset_index(drop=True)

    # Inject missing numeric and unseen validation categories.
    X_val.loc[0, "Children"] = np.nan
    X_val.loc[0, "Country"] = "UNSEEN_VAL_COUNTRY"
    X_val.loc[1, "Agent"] = "999999"
    X_val.loc[2, "Meal"] = "UNSEEN_MEAL"

    prep = build_exp_0009_preprocessor().fit(X_tr)
    raw_val = prep.transform(X_val)
    arr_val = raw_val.toarray() if hasattr(raw_val, "toarray") else np.asarray(raw_val)
    names = list(prep.get_feature_names_out())

    assert np.isfinite(arr_val).all()
    assert not any("UNSEEN_VAL_COUNTRY" in n for n in names)
    assert not any("999999" in n for n in names)
    assert not any("UNSEEN_MEAL" in n for n in names)

    # Verify training-fold median imputation (not validation median).
    expected_med = float(X_tr["Children"].median())
    children_idx = [i for i, n in enumerate(names) if n.endswith("__Children")][0]
    guests_idx = [i for i, n in enumerate(names) if n.endswith("__TotalGuests")][0]
    assert arr_val[0, children_idx] == expected_med
    assert arr_val[0, guests_idx] == (
        float(X_val.loc[0, "Adults"]) + expected_med + float(X_val.loc[0, "Babies"])
    )


def test_run_exp_0012_metrics_reproducibility_journal_and_zero_test_access(
    tmp_path: Path,
) -> None:
    # Record locked real snapshot hashes to confirm zero side effects.
    real_exp_dir = Path("docs/regression_journal/experiments")
    locked_before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(real_exp_dir.glob("EXP-00*.json"))
        if p.stem <= "EXP-0011"
    }

    df = _synthetic_hotel_df(n_rows=140, seed=41)
    data_csv = tmp_path / "synthetic.csv"
    df.to_csv(data_csv, index=False)
    split_path = tmp_path / "split.json"
    journal_dir = tmp_path / "journal"
    fast_et = ExtraTreesRegressor(n_estimators=15, max_depth=6, random_state=42, n_jobs=1)

    res1 = run_exp_0012(
        data_path=data_csv,
        split_path=split_path,
        output_dir=tmp_path / "exp_run1",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        estimator=fast_et,
        expected_fold_digest=None,
        register_in_journal=True,
    )

    rec1 = res1["record"]
    assert rec1["experiment_id"] == "EXP-0012"
    assert rec1["stage"] == "model_comparison"
    assert rec1["status"] == "completed"
    assert rec1["cv_protocol"]["test_set_evaluated"] is False
    assert rec1["cv_protocol"]["fold_verification"]["zero_group_overlap_verified"] is True
    assert rec1["cv_protocol"]["fold_verification"]["exact_single_validation_coverage_verified"]
    assert len(rec1["models"]) == 1

    m1 = rec1["models"][0]
    assert m1["model"] == MODEL_LABEL
    assert len(m1["fold_rmse"]) == 5
    assert len(m1["fold_mse"]) == 5
    assert len(m1["fold_mae"]) == 5
    assert len(m1["fold_r2"]) == 5
    assert len(m1["fold_fit_time_s"]) == 5
    assert len(m1["fold_predict_time_s"]) == 5
    assert len(m1["fold_eval_time_s"]) == 5
    assert np.isfinite(m1["cv_rmse_mean"]) and m1["cv_rmse_mean"] > 0.0
    # MSE mean/std must be computed independently from per-fold MSE (not mean(RMSE)^2).
    assert np.isclose(m1["cv_mse_mean"], float(np.mean(m1["fold_mse"])))
    assert np.isclose(m1["cv_mse_std"], float(np.std(m1["fold_mse"])))
    assert np.allclose(
        m1["fold_mse"],
        np.asarray(m1["fold_rmse"], dtype=float) ** 2,
        rtol=1e-12,
    )

    # Output & journal artifacts created cleanly.
    assert (tmp_path / "exp_run1" / EXP_CSV_FILENAME).is_file()
    assert (tmp_path / "exp_run1" / EXP_JSON_FILENAME).is_file()
    assert (tmp_path / "exp_run1" / EXP_MD_FILENAME).is_file()
    assert (journal_dir / EXPERIMENTS_SUBDIR / "EXP-0012.json").is_file()
    assert (journal_dir / CSV_FILENAME).is_file()
    assert (journal_dir / JSONL_FILENAME).is_file()
    assert (journal_dir / MD_FILENAME).is_file()

    # Reproducibility check with identical seed.
    res2 = run_exp_0012(
        data_path=data_csv,
        split_path=split_path,
        output_dir=tmp_path / "exp_run2",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        estimator=fast_et,
        expected_fold_digest=rec1["cv_protocol"]["fold_verification"]["fold_assignment_digest"],
        register_in_journal=False,
    )
    m2 = res2["record"]["models"][0]
    assert np.allclose(m1["fold_rmse"], m2["fold_rmse"])
    assert np.allclose(m1["fold_mse"], m2["fold_mse"])
    assert np.allclose(m1["fold_mae"], m2["fold_mae"])
    assert np.allclose(m1["fold_r2"], m2["fold_r2"])

    # Digest guard fails loudly on mismatch.
    with pytest.raises(ValueError, match="GroupKFold digest mismatch"):
        run_exp_0012(
            data_path=data_csv,
            split_path=split_path,
            output_dir=tmp_path / "exp_bad_digest",
            journal_dir=journal_dir,
            cv_folds=5,
            seed=42,
            estimator=fast_et,
            expected_fold_digest="0000000000000000",
            register_in_journal=False,
        )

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

    res_poisoned = run_exp_0012(
        data_path=poisoned_csv,
        split_path=poisoned_split,
        output_dir=tmp_path / "exp_poisoned",
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        estimator=fast_et,
        expected_fold_digest=rec1["cv_protocol"]["fold_verification"]["fold_assignment_digest"],
        register_in_journal=False,
    )
    mp = res_poisoned["record"]["models"][0]
    assert np.allclose(m1["fold_rmse"], mp["fold_rmse"])
    assert np.allclose(m1["fold_mse"], mp["fold_mse"])
    assert np.allclose(m1["fold_mae"], mp["fold_mae"])
    assert np.allclose(m1["fold_r2"], mp["fold_r2"])

    # Confirm locked real snapshots EXP-0001..EXP-0011 are unchanged.
    locked_after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(real_exp_dir.glob("EXP-00*.json"))
        if p.stem <= "EXP-0011"
    }
    assert locked_after == locked_before


def test_locked_training_split_produces_exact_fold_digest() -> None:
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
