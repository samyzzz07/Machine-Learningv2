"""Focused unit tests for EXP-0005 (TotalNights and TotalGuests for tree models)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost

from hotel_booking.regression.experiments.exp_0005_derived_features import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    build_exp_0005_preprocessor,
    run_exp_0005,
)
from hotel_booking.regression.experiments.experiment_journal import (
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
)
from models.shared.preprocessing.regression import build_preprocessor, get_xy
from tests.test_regression_baseline_comparison import make_synthetic_cleaned_df


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def test_derived_features_preserve_v1_and_handle_zero_nights_correctly() -> None:
    df = make_synthetic_cleaned_df(60)
    # Force explicit zero-night bookings and known multi-guest rows.
    df.loc[0, ["StaysInWeekendNights", "StaysInWeekNights"]] = [0, 0]
    df.loc[0, ["Adults", "Children", "Babies"]] = [2, 1, 1]
    X, _ = get_xy(df)

    v1_pre = build_preprocessor()
    exp_pre = build_exp_0005_preprocessor()

    X_v1 = _to_dense(v1_pre.fit_transform(X))
    X_exp = _to_dense(exp_pre.fit_transform(X))

    v1_names = list(v1_pre.get_feature_names_out())
    exp_names = list(exp_pre.get_feature_names_out())

    assert X_exp.shape == (X_v1.shape[0], X_v1.shape[1] + 2)
    assert exp_names[:-2] == v1_names
    assert exp_names[-2:] == ["derived__TotalNights", "derived__TotalGuests"]

    # All original V1 columns (including the 5 component source columns) remain intact.
    assert np.allclose(X_exp[:, :-2], X_v1)

    expected_nights = (X["StaysInWeekendNights"] + X["StaysInWeekNights"]).to_numpy(dtype=float)
    expected_guests = (X["Adults"] + X["Children"] + X["Babies"]).to_numpy(dtype=float)
    assert np.allclose(X_exp[:, -2], expected_nights)
    assert np.allclose(X_exp[:, -1], expected_guests)
    assert X_exp[0, -2] == 0.0  # zero-night booking preserved accurately
    assert X_exp[0, -1] == 4.0  # 2 adults + 1 child + 1 baby


def test_derived_features_impute_missing_components_with_training_median() -> None:
    df = make_synthetic_cleaned_df(50)
    X, _ = get_xy(df)
    med_week = float(X["StaysInWeekNights"].median())
    med_children = float(X["Children"].median())

    fitted = build_exp_0005_preprocessor().fit(X)
    val = X.iloc[:2].copy()
    val["StaysInWeekNights"] = val["StaysInWeekNights"].astype(float)
    val["Children"] = val["Children"].astype(float)
    val.iloc[0, val.columns.get_loc("StaysInWeekendNights")] = 2
    val.iloc[0, val.columns.get_loc("StaysInWeekNights")] = np.nan
    val.iloc[0, val.columns.get_loc("Adults")] = 2
    val.iloc[0, val.columns.get_loc("Children")] = np.nan
    val.iloc[0, val.columns.get_loc("Babies")] = 1

    transformed = _to_dense(fitted.transform(val))
    names = list(fitted.get_feature_names_out())
    assert np.isfinite(transformed).all()
    # Original imputed columns and derived totals stay mutually consistent.
    assert np.isclose(transformed[0, names.index("num__StaysInWeekNights")], med_week)
    assert np.isclose(transformed[0, names.index("num__Children")], med_children)
    assert np.isclose(transformed[0, -2], 2.0 + med_week)
    assert np.isclose(transformed[0, -1], 2.0 + med_children + 1.0)


def test_run_exp_0005_evaluates_four_configs_and_keeps_test_set_untouched(tmp_path: Path) -> None:
    df = make_synthetic_cleaned_df(120)
    data_csv = tmp_path / "cleaned.csv"
    df.to_csv(data_csv, index=False)

    split_path = tmp_path / "train_test_split_v1.json"
    out_clean = tmp_path / "exp_clean"
    journal_dir = tmp_path / "journal"

    res_clean = run_exp_0005(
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

    snap = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0005.json").read_text("utf-8"))
    assert snap["experiment_id"] == "EXP-0005"
    assert snap["provenance"] == "recorded_automatically"
    assert snap["stage"] == "preprocessing"
    assert snap["status"] == "completed"
    assert snap["cv_protocol"]["test_set_evaluated"] is False
    assert snap["reproducibility"]["package_versions"]["xgboost"] == xgboost.__version__
    assert {m["model"] for m in snap["models"]} == {
        "XGBRegressor (V1)",
        "XGBRegressor (V1 + Derived)",
        "RandomForestRegressor (V1)",
        "RandomForestRegressor (V1 + Derived)",
    }
    for m in snap["models"]:
        assert len(m["fold_rmse"]) == 5
        assert np.isfinite(m["fold_rmse"]).all()
        if m["base_model"] == "XGBRegressor":
            assert m["effective_hyperparameters"]["n_estimators"] == 100
            assert m["effective_hyperparameters"]["max_depth"] == 6
    assert len((journal_dir / JSONL_FILENAME).read_text("utf-8").splitlines()) == 1

    # Poison held-out test rows to prove they never enter preprocessing or CV.
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    test_idx = split_payload["test_indices"]
    poisoned_df = df.copy()
    poisoned_df.loc[test_idx, "ADR"] = 1_000_000.0
    poisoned_df.loc[test_idx, "StaysInWeekNights"] = 999
    poisoned_df.loc[test_idx, "Adults"] = 99
    poisoned_csv = tmp_path / "poisoned.csv"
    poisoned_df.to_csv(poisoned_csv, index=False)

    poisoned_split = tmp_path / "poisoned_split.json"
    split_copy = dict(split_payload)
    split_copy["dataset_sha256"] = None
    poisoned_split.write_text(json.dumps(split_copy), encoding="utf-8")

    res_poisoned = run_exp_0005(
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
        assert np.allclose(clean_by_label[label]["fold_mae"], poison_by_label[label]["fold_mae"])
        assert np.allclose(clean_by_label[label]["fold_r2"], poison_by_label[label]["fold_r2"])
