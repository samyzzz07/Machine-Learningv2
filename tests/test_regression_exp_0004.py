"""Focused tests for EXP-0004 (numeric feature scaling for linear models)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hotel_booking.regression.experiments.exp_0004_numeric_scaling import (
    EXP_CSV_FILENAME,
    EXP_JSON_FILENAME,
    EXP_MD_FILENAME,
    run_exp_0004,
)
from hotel_booking.regression.experiments.experiment_journal import (
    EXPERIMENTS_SUBDIR,
    JSONL_FILENAME,
)
from models.shared.preprocessing.regression import (
    NUMERIC_FEATURES,
    build_preprocessor,
    get_xy,
)
from tests.test_regression_baseline_comparison import make_synthetic_cleaned_df


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def test_v1_scale_numeric_scales_only_numeric_columns_and_leaves_ohe_unscaled() -> None:
    df = make_synthetic_cleaned_df(80)
    X, _ = get_xy(df)

    ref_pre = build_preprocessor(scale_numeric=False)
    scaled_pre = build_preprocessor(scale_numeric=True)

    X_ref = _to_dense(ref_pre.fit_transform(X))
    X_scaled = _to_dense(scaled_pre.fit_transform(X))
    names = list(scaled_pre.get_feature_names_out())

    assert X_scaled.shape == X_ref.shape
    num_idx = [i for i, n in enumerate(names) if n.startswith("num__")]
    cat_idx = [i for i, n in enumerate(names) if not n.startswith("num__")]
    assert len(num_idx) == len(NUMERIC_FEATURES)

    # Numeric features are standardized on the training fit (zero mean; unit std if non-constant).
    assert np.allclose(X_scaled[:, num_idx].mean(axis=0), 0.0, atol=1e-12)
    for col in num_idx:
        if np.std(X_ref[:, col]) > 0:
            assert np.isclose(np.std(X_scaled[:, col]), 1.0, atol=1e-12)

    # One-hot encoded categorical columns are bit-for-bit unchanged (still binary {0, 1}).
    assert np.array_equal(X_scaled[:, cat_idx], X_ref[:, cat_idx])
    assert set(np.unique(X_scaled[:, cat_idx])).issubset({0.0, 1.0})


def test_run_exp_0004_evaluates_both_conditions_and_keeps_test_set_untouched(
    tmp_path: Path,
) -> None:
    df = make_synthetic_cleaned_df(120)
    data_csv = tmp_path / "cleaned.csv"
    df.to_csv(data_csv, index=False)

    split_path = tmp_path / "train_test_split_v1.json"
    out_clean = tmp_path / "exp_clean"
    journal_dir = tmp_path / "journal"

    res_clean = run_exp_0004(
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

    snap = json.loads((journal_dir / EXPERIMENTS_SUBDIR / "EXP-0004.json").read_text("utf-8"))
    assert snap["experiment_id"] == "EXP-0004"
    assert snap["provenance"] == "recorded_automatically"
    assert snap["stage"] == "preprocessing"
    assert snap["status"] == "completed"
    assert snap["cv_protocol"]["test_set_evaluated"] is False
    assert {m["model"] for m in snap["models"]} == {
        "Ridge (scale_numeric=False)",
        "Ridge (scale_numeric=True)",
        "LinearRegression (scale_numeric=False)",
        "LinearRegression (scale_numeric=True)",
    }
    for m in snap["models"]:
        assert len(m["fold_rmse"]) == 5
        assert np.isfinite(m["fold_rmse"]).all()
    assert len((journal_dir / JSONL_FILENAME).read_text("utf-8").splitlines()) == 1

    # Poison every held-out test row to prove test rows never enter scaling or CV.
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

    res_poisoned = run_exp_0004(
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
