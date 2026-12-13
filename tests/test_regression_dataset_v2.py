from __future__ import annotations

import pandas as pd
import pytest

from hotel_booking.regression.dataset_v2 import (
    BOOKING_TIME_COLUMNS,
    V2_DROPPED_RAW_COLUMNS,
    build_v2_regression_dataset,
    build_v2_zero_leakage_splits,
    count_overlapping_profiles,
    split_v2_train_test,
)
from hotel_booking.regression.preprocessing_v2 import (
    build_v2_catboost_preprocessor,
    build_v2_native_categorical_preprocessor,
    build_v2_ohe_preprocessor,
    extract_v2_xy,
)
from models.shared.preprocessing.regression import FORBIDDEN


def _make_raw_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "IsCanceled": 0,
        "LeadTime": 30,
        "ArrivalDateYear": 2016,
        "ArrivalDateMonth": "July",
        "ArrivalDateWeekNumber": 28,
        "ArrivalDateDayOfMonth": 10,
        "StaysInWeekendNights": 1,
        "StaysInWeekNights": 2,
        "Adults": 2,
        "Children": 0.0,
        "Babies": 0,
        "Meal": "BB",
        "Country": "PRT",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0,
        "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 0,
        "ReservedRoomType": "A",
        "AssignedRoomType": "A",
        "BookingChanges": 0,
        "DepositType": "No Deposit",
        "Agent": "9",
        "Company": pd.NA,
        "DaysInWaitingList": 0,
        "CustomerType": "Transient",
        "ADR": 100.0,
        "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 0,
        "ReservationStatus": "Check-Out",
        "ReservationStatusDate": pd.Timestamp("2016-07-13"),
    }
    row.update(overrides)
    return row


def test_v2_drops_unused_cols_and_adr_zero_then_averages_twins() -> None:
    raw = pd.DataFrame(
        [
            # Twins differing in post-booking cols AND Country/DepositType -> collapse & average!
            _make_raw_row(ADR=100.0, Country="PRT", DepositType="No Deposit", IsCanceled=0),
            _make_raw_row(ADR=120.0, Country="ESP", DepositType="Non Refund", IsCanceled=1),
            # Same profile with ADR == 0 -> dropped BEFORE averaging!
            _make_raw_row(ADR=0.0, Country="FRA"),
            # Same profile with missing Children (filled to 0) -> averaged with above (mean=120.0)
            _make_raw_row(ADR=140.0, Children=pd.NA, Country="GBR"),
            # Impossible/outlier rows must be removed
            _make_raw_row(LeadTime=5, ADR=5400.0),
            _make_raw_row(LeadTime=6, Adults=0, ADR=90.0),
            _make_raw_row(LeadTime=7, Babies=9, ADR=90.0),
            # Distinct profile with missing Agent (becomes 0) and Agent="0" -> collapse (mean=90.0)
            _make_raw_row(LeadTime=15, Agent=pd.NA, ADR=80.0),
            _make_raw_row(LeadTime=15, Agent="0", ADR=100.0),
        ]
    )

    collapsed, summary = build_v2_regression_dataset(raw)

    assert summary["n_raw"] == 9
    assert summary["n_impossible_or_outlier_rows_removed"] == 3
    assert summary["n_nonpositive_adr_removed"] == 1
    assert summary["n_after_positive_adr"] == 5
    assert summary["n_unique_profiles"] == 2
    assert summary["n_duplicate_rows_collapsed"] == 3
    assert summary["n_multi_adr_groups_averaged"] == 2

    assert list(collapsed.columns) == BOOKING_TIME_COLUMNS + ["ADR"]
    assert not (set(collapsed.columns) & set(FORBIDDEN))
    assert not (set(collapsed.columns) & set(V2_DROPPED_RAW_COLUMNS))
    assert (collapsed["ADR"] > 0).all()

    lt30 = collapsed.loc[collapsed["LeadTime"] == 30]
    lt15 = collapsed.loc[collapsed["LeadTime"] == 15]
    assert len(lt30) == 1
    assert len(lt15) == 1
    assert lt30["ADR"].iloc[0] == pytest.approx(120.0)
    assert lt15["ADR"].iloc[0] == pytest.approx(90.0)
    assert int(lt15["Agent"].iloc[0]) == 0


def test_v2_split_has_zero_25f_overlap_and_plugs_into_preprocessing_v2() -> None:
    rows = [
        _make_raw_row(
            LeadTime=i,
            ArrivalDateDayOfMonth=(i % 28) + 1,
            Country="PRT",
            Agent="9" if i % 3 else "14",
            ADR=80.0 + float(i),
        )
        for i in range(60)
    ]
    # Add twins differing ONLY in dropped Country + post-booking column
    for i in range(10):
        rows.append(
            _make_raw_row(
                LeadTime=i,
                ArrivalDateDayOfMonth=(i % 28) + 1,
                Country="DEU",
                Agent="9" if i % 3 else "14",
                ADR=100.0 + float(i),
                TotalOfSpecialRequests=2,
            )
        )

    collapsed, _ = build_v2_regression_dataset(pd.DataFrame(rows))
    assert len(collapsed) == 60

    train_df, test_df = split_v2_train_test(collapsed, test_size=0.2, random_state=42)
    assert len(train_df) == 48
    assert len(test_df) == 12
    assert count_overlapping_profiles(train_df, test_df) == 0

    # Plugs directly into self-contained preprocessing_v2 with 0% overlap in 25-feature space.
    X_tr, y_tr = extract_v2_xy(train_df)
    X_te, y_te = extract_v2_xy(test_df)
    assert len(X_tr) == len(y_tr) == 48
    assert len(X_te) == len(y_te) == 12

    cb_prep = build_v2_catboost_preprocessor().fit(X_tr)
    Z_tr = cb_prep.transform(X_tr)
    Z_te = cb_prep.transform(X_te)
    assert Z_te.shape == (12, 25)
    assert int(Z_tr.duplicated().sum()) == 0
    tr_25_keys = set(Z_tr.itertuples(index=False, name=None))
    assert sum(1 for r in Z_te.itertuples(index=False, name=None) if r in tr_25_keys) == 0

    nat_prep = build_v2_native_categorical_preprocessor().fit(X_tr)
    ohe_prep = build_v2_ohe_preprocessor().fit(X_tr)
    assert nat_prep.transform(X_te).shape == (12, 25)
    assert ohe_prep.transform(X_te).shape[0] == 12


def test_v2_3x_iqr_drops_extreme_adr_outliers_from_cleaned_input() -> None:
    rows = []
    for i in range(40):
        rows.append(
            {
                "date": f"2016-07-{(i % 28) + 1:02d}",
                "LeadTime": i,
                "StaysInWeekendNights": 1,
                "StaysInWeekNights": 2,
                "Adults": 2,
                "Children": 0.0,
                "Babies": 0,
                "PreviousCancellations": 0,
                "PreviousBookingsNotCanceled": 0,
                "Meal": "BB",
                "MarketSegment": "Online TA",
                "IsRepeatedGuest": 0,
                "ReservedRoomType": "A",
                "Agent": 9.0,
                "CustomerType": "Transient",
                "Country": "PRT",
                "ADR": 90.0 + float(i % 20),
            }
        )
    # Add one extreme ADR outlier (510.0) that exceeds Q3 + 3.0 * IQR.
    rows.append({**rows[0], "LeadTime": 999, "ADR": 510.0})

    collapsed, summary = build_v2_regression_dataset(pd.DataFrame(rows), iqr_multiplier=3.0)
    assert summary["iqr_multiplier"] == 3.0
    assert summary["n_iqr_outliers_removed"] == 1
    assert summary["n_unique_profiles"] == 40
    assert float(collapsed["ADR"].max()) < 200.0


def test_v2_zero_leakage_splits_keep_test_untrimmed_and_filter_train_only() -> None:
    rows = []
    for i in range(50):
        rows.append(
            {
                "date": f"2016-07-{(i % 28) + 1:02d}",
                "LeadTime": i,
                "StaysInWeekendNights": 1,
                "StaysInWeekNights": 2,
                "Adults": 2,
                "Children": 0.0,
                "Babies": 0,
                "PreviousCancellations": 0,
                "PreviousBookingsNotCanceled": 0,
                "Meal": "BB",
                "MarketSegment": "Online TA",
                "IsRepeatedGuest": 0,
                "ReservedRoomType": "A",
                "Agent": 9.0,
                "CustomerType": "Transient",
                "Country": "PRT",
                "ADR": 95.0 + float(i % 15),
            }
        )
    # Train extreme outlier & train ADR==0 (must be removed from train only)
    rows[0]["ADR"] = 510.0
    rows[1]["ADR"] = 0.0
    # Test extreme outlier, test ADR==0, and a train twin matching test index 40
    rows[40]["ADR"] = 110.0
    rows[2] = {**rows[40], "ADR": 130.0}  # train twin of test row 40 -> dropped from train!
    rows[41]["ADR"] = 0.0  # must remain in untrimmed test!
    rows[42]["ADR"] = 480.0  # must remain in untrimmed test!

    cleaned_df = pd.DataFrame(rows)
    train_df, test_df, summary = build_v2_zero_leakage_splits(
        cleaned_df,
        train_indices=list(range(40)),
        test_indices=list(range(40, 50)),
        iqr_multiplier=3.0,
    )

    assert len(test_df) == 10  # untrimmed & unaveraged!
    assert (test_df["ADR"] == 0.0).sum() == 1
    assert float(test_df["ADR"].max()) == 480.0
    assert (train_df["ADR"] > 0).all()
    assert float(train_df["ADR"].max()) < 200.0
    assert count_overlapping_profiles(train_df, test_df) == 0
    assert summary["n_train_rows_removed_matching_test_profiles"] == 1
    assert summary["test_untrimmed_and_unaveraged"] is True
