"""Focused unit tests for EXP-0007 (ADR-zero sensitivity analysis)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from sklearn.base import BaseEstimator, RegressorMixin

from hotel_booking.regression.experiments.exp_0006_grouped_cv import build_and_verify_grouped_folds
from hotel_booking.regression.experiments.exp_0007_adr_zero_sensitivity import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    EXP_SUBSET_CSV_FILENAME,
    _aggregate_subset_folds,
    compute_subset_metrics,
    evaluate_adr_zero_sensitivity,
    run_exp_0007,
)
from hotel_booking.regression.experiments.experiment_journal import (
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
)
from models.shared.preprocessing.regression import get_xy
from tests.test_regression_baseline_comparison import make_synthetic_cleaned_df


class _SpyMeanRegressor(RegressorMixin, BaseEstimator):
    """Records training targets and validation row counts while predicting train mean."""

    fit_y_records: list[np.ndarray] = []
    predict_lengths: list[int] = []

    def fit(self, X, y):
        del X
        arr = np.asarray(y, dtype=float)
        type(self).fit_y_records.append(arr.copy())
        self.mean_ = float(np.mean(arr))
        return self

    def predict(self, X):
        n = X.shape[0]
        type(self).predict_lengths.append(int(n))
        return np.full(n, self.mean_, dtype=float)


def test_subset_metrics_calculate_mse_independently_and_handle_zero_variance_r2() -> None:
    # Two folds with different RMSEs: mean(MSE) = (100 + 400)/2 = 250 != mean(RMSE)^2 = 15^2 = 225.
    m1 = compute_subset_metrics(np.array([10.0, 20.0]), np.array([20.0, 10.0]))  # RMSE=10, MSE=100
    m2 = compute_subset_metrics(np.array([10.0, 30.0]), np.array([30.0, 10.0]))  # RMSE=20, MSE=400
    assert np.isclose(m1["mse"], 100.0) and np.isclose(m1["rmse"], 10.0)
    assert np.isclose(m2["mse"], 400.0) and np.isclose(m2["rmse"], 20.0)
    assert np.isclose(m1["mae"], 10.0) and np.isclose(m2["mae"], 20.0)
    assert m1["r2"] is not None and m2["r2"] is not None

    agg = _aggregate_subset_folds([m1, m2])
    assert np.isclose(agg["rmse_mean"], 15.0)
    assert np.isclose(agg["mse_mean"], 250.0)
    assert not np.isclose(agg["mse_mean"], agg["rmse_mean"] ** 2)

    # On ADR == 0 subset, target variance is zero so R² must be None (not misleadingly finite).
    zero_m = compute_subset_metrics(np.array([0.0, 0.0, 0.0]), np.array([10.0, 20.0, 30.0]))
    assert zero_m["r2"] is None
    assert zero_m["r2_undefined_reason"] == "zero_target_variance"
    assert np.isclose(zero_m["mae"], 20.0)
    assert np.isclose(zero_m["mse"], (100.0 + 400.0 + 900.0) / 3.0)
    assert np.isclose(zero_m["rmse"], np.sqrt(zero_m["mse"]))


def test_filtering_occurs_only_in_training_and_validation_folds_stay_identical() -> None:
    df = make_synthetic_cleaned_df(100)
    # Ensure ample ADR == 0 rows across multiple profiles so every fold sees both classes.
    df.loc[df.index[::8], "ADR"] = 0.0
    X, y = get_xy(df)
    folds, _gids, verification = build_and_verify_grouped_folds(X, n_splits=5, seed=42)

    _SpyMeanRegressor.fit_y_records = []
    _SpyMeanRegressor.predict_lengths = []

    _sum_df, _sub_df, records = evaluate_adr_zero_sensitivity(
        X.reset_index(drop=True),
        y.reset_index(drop=True),
        folds=folds,
        fold_digest=verification["fold_assignment_digest"],
        seed=42,
        estimators={"XGBRegressor": _SpyMeanRegressor()},
    )

    assert len(records) == 2
    all_rec, pos_rec = records[0], records[1]
    assert all_rec["train_condition"] == "all_train"
    assert pos_rec["train_condition"] == "positive_adr_train"

    # First 5 fits are all_train (contain zeros); next 5 fits are positive_adr_train (strictly > 0).
    assert len(_SpyMeanRegressor.fit_y_records) == 10
    for y_fit in _SpyMeanRegressor.fit_y_records[:5]:
        assert (y_fit == 0.0).any()
    for y_fit in _SpyMeanRegressor.fit_y_records[5:]:
        assert (y_fit > 0.0).all()

    # Every validation fold has identical complete row counts under both training conditions.
    assert _SpyMeanRegressor.predict_lengths[:5] == _SpyMeanRegressor.predict_lengths[5:]
    assert sum(_SpyMeanRegressor.predict_lengths[:5]) == len(X)
    for f_all, f_pos in zip(
        all_rec["fold_training_counts"], pos_rec["fold_training_counts"], strict=True
    ):
        assert f_all["n_train_rows_excluded_zero_adr"] == 0
        assert f_pos["n_train_rows_excluded_zero_adr"] > 0
        assert f_all["n_val_rows_all"] == f_pos["n_val_rows_all"]
        assert f_all["n_val_rows_zero_adr"] == f_pos["n_val_rows_zero_adr"]
        assert (
            f_all["n_val_rows_positive_adr"] + f_all["n_val_rows_zero_adr"]
            == f_all["n_val_rows_all"]
        )


def test_run_exp_0007_saves_artifacts_logs_journal_and_keeps_test_set_untouched(
    tmp_path: Path,
) -> None:
    df = make_synthetic_cleaned_df(120)
    df.loc[df.index[::10], "ADR"] = 0.0  # ensure zero-ADR rows in train and validation folds
    data_csv = tmp_path / "cleaned.csv"
    df.to_csv(data_csv, index=False)
    data_bytes_before = data_csv.read_bytes()

    split_path = tmp_path / "train_test_split_v1.json"
    out_clean = tmp_path / "exp_clean"
    journal_dir = tmp_path / "journal"

    res_clean = run_exp_0007(
        data_path=data_csv,
        split_path=split_path,
        output_dir=out_clean,
        journal_dir=journal_dir,
        cv_folds=5,
        seed=42,
        register_in_journal=True,
    )

    # Source dataset file is completely unmodified.
    assert data_csv.read_bytes() == data_bytes_before
    assert (out_clean / EXP_CSV_FILENAME).is_file()
    assert (out_clean / EXP_SUBSET_CSV_FILENAME).is_file()
    assert (out_clean / EXP_JSON_FILENAME).is_file()
    assert (out_clean / EXP_MD_FILENAME).is_file()

    snap = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0007.json").read_text("utf-8"))
    assert snap["experiment_id"] == "EXP-0007"
    assert snap["provenance"] == "recorded_automatically"
    assert snap["status"] == "completed"
    assert snap["cv_protocol"]["splitter"] == "GroupKFold"
    assert snap["cv_protocol"]["test_set_evaluated"] is False
    assert snap["reproducibility"]["package_versions"]["xgboost"] == xgboost.__version__
    assert len(snap["models"]) == 4
    for m in snap["models"]:
        assert len(m["fold_rmse"]) == 5
        assert len(m["fold_mse"]) == 5
        assert np.isclose(m["cv_mse_mean"], float(np.mean(m["fold_mse"])))
        assert set(m["subset_metrics"].keys()) == {"all_val", "positive_adr_val", "zero_adr_val"}
        assert m["subset_metrics"]["zero_adr_val"]["r2_mean"] is None
    assert len((journal_dir / JSONL_FILENAME).read_text("utf-8").splitlines()) == 1

    # Poison every held-out test row to prove test rows never enter filtering, grouping, or CV.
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

    res_poisoned = run_exp_0007(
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

    sub_df = pd.read_csv(out_clean / EXP_SUBSET_CSV_FILENAME)
    assert len(sub_df) == 4 * 3  # 4 configs x 3 subsets
