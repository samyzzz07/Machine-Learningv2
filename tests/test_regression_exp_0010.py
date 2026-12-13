"""Focused tests for EXP-0010 (CatBoost, LightGBM, HGBR, XGBoost, RF comparison)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor

from hotel_booking.regression.experiments.exp_0006_grouped_cv import build_and_verify_grouped_folds
from hotel_booking.regression.experiments.exp_0009_calendar_features import (
    build_exp_0009_preprocessor,
    prepare_exp_0009_inputs,
)
from hotel_booking.regression.experiments.exp_0010_model_comparison import (
    EXPECTED_FOLD_DIGEST,
    HGBR_CAT_INDICES,
    MODEL_ORDER,
    TABULAR_ALL_COLUMNS,
    TABULAR_CATEGORICAL_COLUMNS,
    TABULAR_NUMERIC_COLUMNS,
    CatBoostTabularPreprocessor,
    HGBRTabularPreprocessor,
    LightGBMTabularPreprocessor,
    run_exp_0010,
)
from models.shared.preprocessing.regression import CLEANED_PATH


def _synthetic_hotel_df(n_rows: int = 120, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=90, freq="D")
    chosen_dates = rng.choice(dates, size=n_rows)
    lead = rng.integers(0, 120, size=n_rows)
    wknd = rng.integers(0, 3, size=n_rows)
    week = rng.integers(1, 5, size=n_rows)
    adults = rng.integers(1, 4, size=n_rows)
    children = rng.choice([0.0, 1.0, np.nan], size=n_rows, p=[0.75, 0.2, 0.05])
    babies = rng.integers(0, 2, size=n_rows)
    rooms = rng.choice(["A", "D", "E"], size=n_rows)
    countries = rng.choice(["PRT", "GBR", "FRA", "DEU", "ESP"], size=n_rows)
    agents = rng.choice(["9", "14", "240", "0", None], size=n_rows)
    meals = rng.choice(["BB", "HB", "SC"], size=n_rows)
    segments = rng.choice(["Online TA", "Offline TA/TO", "Direct"], size=n_rows)
    channels = rng.choice(["TA/TO", "Direct", "Corporate"], size=n_rows)
    deposits = rng.choice(["No Deposit", "Non Refund"], size=n_rows)
    customers = rng.choice(["Transient", "Contract"], size=n_rows)
    repeated = rng.integers(0, 2, size=n_rows)
    prev_cancel = rng.integers(0, 2, size=n_rows)
    prev_not_cancel = rng.integers(0, 3, size=n_rows)

    day_of_week = pd.Series(pd.to_datetime(chosen_dates)).dt.day_of_week.to_numpy()
    adr = (
        65.0
        + 0.15 * lead
        + 8.0 * adults
        + 12.0 * (rooms == "E").astype(float)
        + 10.0 * (day_of_week >= 4).astype(float)
        + rng.normal(0.0, 4.0, size=n_rows)
    )
    adr[:4] = 0.0  # Keep realistic ADR == 0 rows for stratified split.

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(chosen_dates).strftime("%Y-%m-%d"),
            "LeadTime": lead,
            "StaysInWeekendNights": wknd,
            "StaysInWeekNights": week,
            "Adults": adults,
            "Children": children,
            "Babies": babies,
            "PreviousCancellations": prev_cancel,
            "PreviousBookingsNotCanceled": prev_not_cancel,
            "Meal": meals,
            "Country": countries,
            "MarketSegment": segments,
            "DistributionChannel": channels,
            "IsRepeatedGuest": repeated,
            "ReservedRoomType": rooms,
            "DepositType": deposits,
            "Agent": agents,
            "CustomerType": customers,
            "ADR": adr,
        }
    )
    # Duplicate several rows to exercise grouped CV behavior.
    df = pd.concat([df, df.iloc[:10].copy()], ignore_index=True)
    return df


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
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=12,
            max_depth=6,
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
        "LGBMRegressor": LGBMRegressor(
            objective="regression",
            n_estimators=12,
            min_child_samples=5,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=12,
            min_samples_leaf=5,
            categorical_features=list(HGBR_CAT_INDICES),
            early_stopping=False,
            random_state=seed,
        ),
    }


def test_fold_local_categorical_and_numeric_preprocessors_no_leakage_or_warnings() -> None:
    df = _synthetic_hotel_df(n_rows=100, seed=7)
    _X_v1, X_cal, _y = prepare_exp_0009_inputs(df)

    X_tr = X_cal.iloc[:80].copy().reset_index(drop=True)
    X_val = X_cal.iloc[80:].copy().reset_index(drop=True)

    # Inject missing numeric, missing categorical, and strictly unseen validation categories.
    X_tr.loc[0, "Children"] = np.nan
    X_val.loc[0, "Children"] = np.nan
    X_val.loc[0, "Country"] = "ZZZ_UNSEEN"
    X_val.loc[1, "Agent"] = "999999"
    X_val.loc[2, "Meal"] = "UNSEEN_MEAL"
    X_val.loc[3, "Country"] = None
    X_val.loc[4, "Agent"] = None

    # 1. LightGBM: unseen categories masked to pd.NA before CategoricalDtype cast (zero warnings).
    lgb_prep = LightGBMTabularPreprocessor().fit(X_tr)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X_tr_lgb = lgb_prep.transform(X_tr)
        X_val_lgb = lgb_prep.transform(X_val)

    pandas_warnings = [w for w in caught if "Categorical" in str(w.message)]
    assert not pandas_warnings, f"Unexpected categorical warnings: {[w.message for w in caught]}"
    assert list(X_tr_lgb.columns) == list(TABULAR_ALL_COLUMNS)
    assert "ZZZ_UNSEEN" not in lgb_prep.categories_["Country"]
    assert "999999" not in lgb_prep.categories_["Agent"]
    assert pd.isna(X_val_lgb.loc[0, "Country"])
    assert pd.isna(X_val_lgb.loc[1, "Agent"])
    assert pd.isna(X_val_lgb.loc[2, "Meal"])
    assert X_val_lgb.loc[4, "Agent"] == "No agent"
    assert np.isfinite(X_val_lgb[list(TABULAR_NUMERIC_COLUMNS)].to_numpy(dtype=float)).all()

    # Training fold median used for validation Children imputation (not validation median).
    expected_children_median = float(X_tr["Children"].median())
    assert X_val_lgb.loc[0, "Children"] == expected_children_median
    expected_total_guests = (
        float(X_val.loc[0, "Adults"]) + expected_children_median + float(X_val.loc[0, "Babies"])
    )
    assert X_val_lgb.loc[0, "TotalGuests"] == expected_total_guests

    # 2. CatBoost: plain object strings, no nulls, unseen categories preserved natively.
    cb_prep = CatBoostTabularPreprocessor().fit(X_tr)
    X_tr_cb = cb_prep.transform(X_tr)
    X_val_cb = cb_prep.transform(X_val)
    assert list(X_tr_cb.columns) == list(TABULAR_ALL_COLUMNS)
    assert "ZZZ_UNSEEN" not in cb_prep.seen_train_categories_["Country"]
    assert X_val_cb.loc[0, "Country"] == "ZZZ_UNSEEN"
    assert X_val_cb.loc[3, "Country"] == "Unknown"
    assert X_val_cb.loc[4, "Agent"] == "No agent"
    for col in TABULAR_CATEGORICAL_COLUMNS:
        assert X_val_cb[col].dtype == object
        assert not X_val_cb[col].isna().any()

    # 3. HGBR: dense float64 array, unseen categories -> np.nan, numeric columns match exactly.
    hgbr_prep = HGBRTabularPreprocessor(min_frequency=3).fit(X_tr)
    X_tr_hgbr = hgbr_prep.transform(X_tr)
    X_val_hgbr = hgbr_prep.transform(X_val)
    assert X_tr_hgbr.shape == (len(X_tr), len(TABULAR_ALL_COLUMNS))
    assert X_val_hgbr.shape == (len(X_val), len(TABULAR_ALL_COLUMNS))
    assert np.allclose(
        X_val_hgbr[:, : len(TABULAR_NUMERIC_COLUMNS)],
        X_val_lgb[list(TABULAR_NUMERIC_COLUMNS)].to_numpy(dtype=float),
    )
    # Country and Agent are the last two columns in HGBR output.
    country_idx = hgbr_prep.output_columns_.index("Country")
    agent_idx = hgbr_prep.output_columns_.index("Agent")
    meal_idx = hgbr_prep.output_columns_.index("Meal")
    assert np.isnan(X_val_hgbr[0, country_idx])
    assert np.isnan(X_val_hgbr[1, agent_idx])
    assert np.isnan(X_val_hgbr[2, meal_idx])

    # 4. Cross-check numeric columns against EXP-0009 sparse preprocessor.
    exp09_prep = build_exp_0009_preprocessor().fit(X_tr)
    raw_09 = exp09_prep.transform(X_val)
    X_val_09 = raw_09.toarray() if hasattr(raw_09, "toarray") else np.asarray(raw_09)
    names_09 = list(exp09_prep.get_feature_names_out())
    for col in TABULAR_NUMERIC_COLUMNS:
        matches = [i for i, n in enumerate(names_09) if n.endswith(f"__{col}")]
        assert len(matches) == 1, f"Expected unique numeric column for {col}, got {matches}"
        assert np.allclose(X_val_09[:, matches[0]], X_val_lgb[col].to_numpy(dtype=float))


def test_run_exp_0010_reproducibility_journal_and_zero_test_access(tmp_path: Path) -> None:
    df = _synthetic_hotel_df(n_rows=140, seed=19)
    data_csv = tmp_path / "synthetic.csv"
    df.to_csv(data_csv, index=False)
    split_path = tmp_path / "split.json"
    journal_dir = tmp_path / "journal"

    res1 = run_exp_0010(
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
    assert rec1["experiment_id"] == "EXP-0010"
    assert rec1["stage"] == "model_comparison"
    assert rec1["status"] == "completed"
    assert rec1["cv_protocol"]["test_set_evaluated"] is False
    assert rec1["cv_protocol"]["fold_verification"]["zero_group_overlap_verified"] is True
    assert rec1["cv_protocol"]["fold_verification"]["exact_single_validation_coverage_verified"]
    assert [m["base_model"] for m in rec1["models"]] == list(MODEL_ORDER)

    for m in rec1["models"]:
        assert len(m["fold_rmse"]) == 5
        assert len(m["fold_mse"]) == 5
        assert len(m["fold_mae"]) == 5
        assert len(m["fold_r2"]) == 5
        assert len(m["fold_fit_time_s"]) == 5
        assert len(m["fold_predict_time_s"]) == 5
        assert np.isfinite(m["cv_rmse_mean"]) and m["cv_rmse_mean"] > 0.0
        # MSE mean must be computed from fold-level MSE (not mean(RMSE)^2).
        assert np.isclose(m["cv_mse_mean"], float(np.mean(m["fold_mse"])))
        assert np.isclose(m["cv_mse_std"], float(np.std(m["fold_mse"])))

    # Journal artifacts created properly.
    assert (journal_dir / "experiments" / "EXP-0010.json").is_file()
    assert (journal_dir / "experiment_registry.csv").is_file()
    assert (journal_dir / "experiment_registry.jsonl").is_file()
    assert (journal_dir / "experiment_journal.md").is_file()

    # Reproducibility check: second run with same seed gives identical metrics and digest.
    res2 = run_exp_0010(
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
    by_model_1 = {m["base_model"]: m for m in rec1["models"]}
    by_model_2 = {m["base_model"]: m for m in res2["record"]["models"]}
    for name in MODEL_ORDER:
        assert np.allclose(by_model_1[name]["fold_rmse"], by_model_2[name]["fold_rmse"])
        assert np.allclose(by_model_1[name]["fold_mse"], by_model_2[name]["fold_mse"])
        assert np.allclose(by_model_1[name]["fold_mae"], by_model_2[name]["fold_mae"])
        assert np.allclose(by_model_1[name]["fold_r2"], by_model_2[name]["fold_r2"])

    # Digest guard must fail loudly on mismatch.
    with pytest.raises(ValueError, match="GroupKFold digest mismatch"):
        run_exp_0010(
            data_path=data_csv,
            split_path=split_path,
            output_dir=tmp_path / "exp_bad_digest",
            journal_dir=journal_dir,
            cv_folds=5,
            seed=42,
            estimators=_fast_estimators(seed=42),
            expected_fold_digest="0000000000000000",
            register_in_journal=False,
        )

    # Held-out test poisoning: corrupt every held-out test row; metrics must stay identical.
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    test_idx = split_payload["test_indices"]
    poisoned_df = df.copy()
    poisoned_df.loc[test_idx, "ADR"] = 1_000_000.0
    poisoned_df.loc[test_idx, "date"] = "2099-12-31"
    poisoned_df.loc[test_idx, "LeadTime"] = 999_999
    poisoned_df.loc[test_idx, "Country"] = "POISONED_TEST_COUNTRY"
    poisoned_csv = tmp_path / "poisoned.csv"
    poisoned_df.to_csv(poisoned_csv, index=False)

    poisoned_split = tmp_path / "poisoned_split.json"
    split_copy = dict(split_payload)
    split_copy["dataset_sha256"] = None
    poisoned_split.write_text(json.dumps(split_copy), encoding="utf-8")

    res_poisoned = run_exp_0010(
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
    by_model_p = {m["base_model"]: m for m in res_poisoned["record"]["models"]}
    for name in MODEL_ORDER:
        assert np.allclose(by_model_1[name]["fold_rmse"], by_model_p[name]["fold_rmse"])
        assert np.allclose(by_model_1[name]["fold_mse"], by_model_p[name]["fold_mse"])
        assert np.allclose(by_model_1[name]["fold_mae"], by_model_p[name]["fold_mae"])
        assert np.allclose(by_model_1[name]["fold_r2"], by_model_p[name]["fold_r2"])


def test_locked_training_split_produces_exact_exp_0006_fold_digest() -> None:
    split_path = Path("outputs/results/regression/train_test_split_v1.json")
    if not CLEANED_PATH.is_file() or not split_path.is_file():
        pytest.skip("Cleaned dataset or locked split not present.")

    df = pd.read_csv(CLEANED_PATH)
    split_info = json.loads(split_path.read_text(encoding="utf-8"))
    # Slice training rows only; never evaluate or inspect held-out test rows.
    X_v1, _X_cal, _y = prepare_exp_0009_inputs(df.iloc[split_info["train_indices"]].copy())
    X_v1_train = X_v1.reset_index(drop=True)
    folds, _group_ids, verification = build_and_verify_grouped_folds(
        X_v1_train, n_splits=5, seed=42
    )
    assert len(folds) == 5
    assert verification["fold_assignment_digest"] == EXPECTED_FOLD_DIGEST
    assert verification["zero_group_overlap_verified"] is True
    assert verification["exact_single_validation_coverage_verified"] is True
