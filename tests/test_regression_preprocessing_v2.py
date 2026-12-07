from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.exceptions import NotFittedError

from hotel_booking.regression.preprocessing_v2 import (
    V2_CATEGORICAL_FEATURES,
    build_v2_catboost_preprocessor,
    build_v2_native_categorical_preprocessor,
    build_v2_ohe_preprocessor,
    extract_v2_xy,
    get_v2_feature_names,
    is_zero_adr_business_rule,
    predict_adr_with_zero_rule,
    validate_v2_inputs,
)


def _make_v2_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-07-01", periods=790, freq="D")
    chosen_dates = rng.choice(dates, size=n_rows, replace=True)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(chosen_dates).strftime("%Y-%m-%d"),
            "LeadTime": rng.integers(0, 200, size=n_rows),
            "StaysInWeekendNights": rng.integers(0, 3, size=n_rows),
            "StaysInWeekNights": rng.integers(1, 6, size=n_rows),
            "Adults": rng.integers(1, 4, size=n_rows),
            "Children": rng.integers(0, 3, size=n_rows),
            "Babies": rng.integers(0, 2, size=n_rows),
            "PreviousCancellations": rng.integers(0, 2, size=n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 3, size=n_rows),
            "Meal": rng.choice(["BB", "HB", "SC"], size=n_rows),
            "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Direct"], size=n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, size=n_rows),
            "ReservedRoomType": rng.choice(["A", "D", "E"], size=n_rows),
            "Agent": rng.choice([0, 9, 14, 240], size=n_rows),
            "CustomerType": rng.choice(["Transient", "Transient-Party"], size=n_rows),
            "ADR": rng.uniform(50.0, 220.0, size=n_rows).round(2),
        }
    )


def _to_dense(matrix: object) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def test_v2_25_feature_schema_and_exact_math() -> None:
    df = _make_v2_df(n_rows=40, seed=7)
    # 2016-07-01 is 366 days after 2015-07-01; LeadTime=10 -> BookingDate 2016-06-21 (356, June).
    df.loc[0, "date"] = "2016-07-01"
    df.loc[0, "LeadTime"] = 10
    df.loc[0, "Adults"] = 2
    df.loc[0, "Children"] = 2
    df.loc[0, "Babies"] = 1

    X, _y = extract_v2_xy(df)
    num_cols, cat_cols, all_cols = get_v2_feature_names()
    assert len(num_cols) == 16
    assert len(cat_cols) == 9
    assert len(all_cols) == 25

    cb = build_v2_catboost_preprocessor().fit(X)
    out = cb.transform(X)
    assert list(out.columns) == all_cols
    assert out.loc[0, "ArrivalDaysSinceStart"] == pytest.approx(366.0)
    assert out.loc[0, "BookingDaysSinceStart"] == pytest.approx(356.0)
    assert out.loc[0, "BookingMonth"] == "June"
    # Children is dropped from model outputs, yet still contributes to TotalGuests (2 + 2 + 1 = 5).
    assert out.loc[0, "TotalGuests"] == pytest.approx(5.0)
    assert all(out[col].dtype == object for col in cat_cols)


def test_v2_rejects_forbidden_target_and_dropped_columns() -> None:
    X, _y = extract_v2_xy(_make_v2_df(n_rows=20, seed=3))
    with pytest.raises(ValueError, match="Forbidden"):
        validate_v2_inputs(X.assign(IsCanceled=0))
    with pytest.raises(ValueError, match="target ADR"):
        validate_v2_inputs(X.assign(ADR=100.0))
    with pytest.raises(ValueError, match="Unapproved"):
        validate_v2_inputs(X.assign(Country="PRT"))


def test_v2_native_categorical_masks_unseen_validation_categories_to_na() -> None:
    df = _make_v2_df(n_rows=100, seed=11)
    X, _y = extract_v2_xy(df)
    X_tr = X.iloc[:80].copy().reset_index(drop=True)
    X_val = X.iloc[80:].copy()
    X_val.index = pd.Index(range(1000, 1000 + len(X_val)))
    X_val.iloc[0, X_val.columns.get_loc("Agent")] = 99999
    X_val.iloc[0, X_val.columns.get_loc("Meal")] = "UNSEEN_MEAL"

    prep = build_v2_native_categorical_preprocessor().fit(X_tr)
    out = prep.transform(X_val)

    assert list(out.index) == list(X_val.index)
    assert all(isinstance(out[col].dtype, pd.CategoricalDtype) for col in V2_CATEGORICAL_FEATURES)
    assert pd.isna(out.loc[1000, "Agent"])
    assert pd.isna(out.loc[1000, "Meal"])
    assert "99999" not in prep.categories_["Agent"]


@pytest.mark.parametrize("empty_col", ["LeadTime", "Children"])
def test_v2_unfitted_and_all_nan_training_numeric_preserves_schema(empty_col: str) -> None:
    df = _make_v2_df(n_rows=100, seed=19)
    X, _y = extract_v2_xy(df)
    X_tr = X.iloc[:80].copy().reset_index(drop=True)
    X_val = X.iloc[80:].copy().reset_index(drop=True)

    for builder in (
        build_v2_native_categorical_preprocessor,
        build_v2_catboost_preprocessor,
        build_v2_ohe_preprocessor,
    ):
        with pytest.raises(NotFittedError):
            builder().transform(X_val)

    X_tr_empty = X_tr.copy()
    X_tr_empty[empty_col] = np.nan
    X_val_missing = X_val.copy()
    X_val_missing.loc[0, empty_col] = np.nan

    num_cols, _, all_cols = get_v2_feature_names()

    out_nat = build_v2_native_categorical_preprocessor().fit(X_tr_empty).transform(X_val_missing)
    assert list(out_nat.columns) == all_cols
    assert np.isfinite(out_nat[num_cols].to_numpy(dtype=float)).all()

    out_cb = build_v2_catboost_preprocessor().fit(X_tr_empty).transform(X_val_missing)
    assert list(out_cb.columns) == all_cols
    assert np.isfinite(out_cb[num_cols].to_numpy(dtype=float)).all()

    ohe_normal = build_v2_ohe_preprocessor().fit(X_tr)
    ohe_empty = build_v2_ohe_preprocessor().fit(X_tr_empty)
    out_ohe = _to_dense(ohe_empty.transform(X_val_missing))
    assert out_ohe.shape[1] == _to_dense(ohe_normal.transform(X_val_missing)).shape[1]
    assert np.isfinite(out_ohe).all()


def test_zero_adr_business_rule_routes_complementary_and_zero_night_stays() -> None:
    df = _make_v2_df(n_rows=4, seed=29)
    X, _y = extract_v2_xy(df)
    # Row 0: Complementary stay -> 0.0
    X.loc[0, "MarketSegment"] = "Complementary"
    # Row 1: 0-night stay -> 0.0
    X.loc[1, "MarketSegment"] = "Online TA"
    X.loc[1, "StaysInWeekendNights"] = 0
    X.loc[1, "StaysInWeekNights"] = 0
    # Row 2 & 3: Normal paid stays -> model predicts [115.5, -5.0] -> clipped to [115.5, 0.0]
    X.loc[2, "MarketSegment"] = "Online TA"
    X.loc[3, "MarketSegment"] = "Direct"

    mask = is_zero_adr_business_rule(X)
    assert mask.tolist() == [True, True, False, False]

    class _StubModel:
        def __init__(self) -> None:
            self.seen_rows = 0

        def predict(self, X_paid: pd.DataFrame) -> np.ndarray:
            self.seen_rows = len(X_paid)
            return np.array([115.5, -5.0])

    stub = _StubModel()
    preds = predict_adr_with_zero_rule(X, stub)
    assert stub.seen_rows == 2
    assert preds.tolist() == [0.0, 0.0, 115.5, 0.0]

    # Missing night counts must NOT trigger the 0-night rule (should flow to the imputer).
    X_nan_nights = X.iloc[[2]].copy()
    X_nan_nights["StaysInWeekendNights"] = np.nan
    X_nan_nights["StaysInWeekNights"] = np.nan
    assert is_zero_adr_business_rule(X_nan_nights).tolist() == [False]
