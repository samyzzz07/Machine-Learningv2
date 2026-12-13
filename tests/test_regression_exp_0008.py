"""Focused unit tests for EXP-0008 (ADR target log1p/expm1 sensitivity)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xgboost
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error

from hotel_booking.regression.experiments.exp_0006_grouped_cv import build_and_verify_grouped_folds
from hotel_booking.regression.experiments.exp_0008_target_log_transform import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    evaluate_target_log_transform,
    inverse_transform_target_expm1,
    run_exp_0008,
    transform_target_log1p,
)
from hotel_booking.regression.experiments.experiment_journal import (
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
)
from models.shared.preprocessing.regression import get_xy
from tests.test_regression_baseline_comparison import make_synthetic_cleaned_df


class _SpyConstantRegressor(RegressorMixin, BaseEstimator):
    """Records exact fit targets and predicts the mean of whatever target space it sees."""

    fit_y_records: list[np.ndarray] = []

    def fit(self, X, y):
        del X
        arr = np.asarray(y, dtype=float)
        type(self).fit_y_records.append(arr.copy())
        self.pred_val_ = float(np.mean(arr))
        return self

    def predict(self, X):
        return np.full(X.shape[0], self.pred_val_, dtype=float)


def test_log1p_and_expm1_handle_zero_and_reject_invalid_or_overflow_values() -> None:
    arr = np.array([0.0, 50.0, 125.5])
    log_arr = transform_target_log1p(arr)
    assert log_arr[0] == 0.0
    assert np.allclose(inverse_transform_target_expm1(log_arr), arr)

    # Reject negative, NaN, and infinite targets before log1p.
    with pytest.raises(ValueError, match="negative"):
        transform_target_log1p(np.array([0.0, -0.01, 100.0]))
    with pytest.raises(ValueError, match="non-finite"):
        transform_target_log1p(np.array([0.0, np.nan, 100.0]))
    with pytest.raises(ValueError, match="non-finite"):
        transform_target_log1p(np.array([0.0, np.inf, 100.0]))

    # Reject non-finite log predictions and expm1 overflow explicitly (no silent clipping).
    with pytest.raises(ValueError, match="non-finite"):
        inverse_transform_target_expm1(np.array([4.0, np.nan]))
    with pytest.raises(ValueError, match="non-finite"):
        inverse_transform_target_expm1(np.array([4.0, 1000.0]))


def test_log1p_transforms_only_train_target_and_scores_inverse_on_original_adr_scale() -> None:
    df = make_synthetic_cleaned_df(100)
    df.loc[df.index[::10], "ADR"] = 0.0
    X, y = get_xy(df)
    X_clean = X.reset_index(drop=True)
    y_clean = y.reset_index(drop=True)
    y_arr = y_clean.to_numpy(dtype=float)

    folds, _gids, verification = build_and_verify_grouped_folds(X_clean, n_splits=5, seed=42)
    _SpyConstantRegressor.fit_y_records = []

    _df, records = evaluate_target_log_transform(
        X_clean,
        y_clean,
        folds=folds,
        fold_digest=verification["fold_assignment_digest"],
        seed=42,
        estimators={"XGBRegressor": _SpyConstantRegressor()},
    )

    assert len(records) == 2
    orig_rec, log_rec = records[0], records[1]
    assert orig_rec["target_condition"] == "original_target"
    assert log_rec["target_condition"] == "log1p_target"
    assert len(_SpyConstantRegressor.fit_y_records) == 10

    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        # Original condition receives raw ADR training targets.
        assert np.allclose(_SpyConstantRegressor.fit_y_records[fold_idx], y_arr[tr_idx])
        # Log condition receives log1p(y_train) strictly.
        y_tr_log = np.log1p(y_arr[tr_idx])
        assert np.allclose(_SpyConstantRegressor.fit_y_records[5 + fold_idx], y_tr_log)

        # Predictions in log space are expm1-inverted and scored against ORIGINAL y_val.
        expected_pred_adr = np.full(len(val_idx), np.expm1(float(np.mean(y_tr_log))), dtype=float)
        expected_mse = float(mean_squared_error(y_arr[val_idx], expected_pred_adr))
        expected_mae = float(mean_absolute_error(y_arr[val_idx], expected_pred_adr))
        assert np.isclose(log_rec["fold_mse"][fold_idx], expected_mse)
        assert np.isclose(log_rec["fold_rmse"][fold_idx], np.sqrt(expected_mse))
        assert np.isclose(log_rec["fold_mae"][fold_idx], expected_mae)


def test_run_exp_0008_saves_artifacts_logs_journal_and_keeps_test_set_untouched(
    tmp_path: Path,
) -> None:
    df = make_synthetic_cleaned_df(120)
    df.loc[df.index[::10], "ADR"] = 0.0
    data_csv = tmp_path / "cleaned.csv"
    df.to_csv(data_csv, index=False)
    data_bytes_before = data_csv.read_bytes()

    split_path = tmp_path / "train_test_split_v1.json"
    out_clean = tmp_path / "exp_clean"
    journal_dir = tmp_path / "journal"

    res_clean = run_exp_0008(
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

    snap = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0008.json").read_text("utf-8"))
    assert snap["experiment_id"] == "EXP-0008"
    assert snap["provenance"] == "recorded_automatically"
    assert snap["status"] == "completed"
    assert snap["cv_protocol"]["splitter"] == "GroupKFold"
    assert snap["cv_protocol"]["test_set_evaluated"] is False
    assert snap["reproducibility"]["package_versions"]["xgboost"] == xgboost.__version__
    assert len(snap["models"]) == 4
    digests = {m["fold_assignment_digest"] for m in snap["models"]}
    assert len(digests) == 1
    for m in snap["models"]:
        assert m["predictions_clipped"] is False
        assert len(m["fold_rmse"]) == 5
        assert len(m["fold_mse"]) == 5
        assert np.isclose(m["cv_mse_mean"], float(np.mean(m["fold_mse"])))
    assert len((journal_dir / JSONL_FILENAME).read_text("utf-8").splitlines()) == 1

    # Poison held-out test rows with negative ADR (-999.0): would crash log1p if touched!
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    test_idx = split_payload["test_indices"]
    poisoned_df = df.copy()
    poisoned_df.loc[test_idx, "ADR"] = -999.0
    poisoned_df.loc[test_idx, "LeadTime"] = 999_999
    poisoned_csv = tmp_path / "poisoned.csv"
    poisoned_df.to_csv(poisoned_csv, index=False)

    poisoned_split = tmp_path / "poisoned_split.json"
    split_copy = dict(split_payload)
    split_copy["dataset_sha256"] = None
    poisoned_split.write_text(json.dumps(split_copy), encoding="utf-8")

    res_poisoned = run_exp_0008(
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
