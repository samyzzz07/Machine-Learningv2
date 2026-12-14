from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_booking.cli import main as cli_main
from hotel_booking.leakage import (
    REGRESSION_LEAKAGE_COLUMNS,
    CausalBookingPaceTransformer,
    FoldSafeTargetEncoder,
    ForwardChainingSplit,
    LeakageViolationError,
    QuantileClipper,
    SettledSeasonPriorTransformer,
    booking_dates_from_features,
    checkout_dates_from_features,
    compute_split_audit,
    near_duplicate_groups,
    run_canary_invariance_check,
    run_leakage_checks,
    select_features_for_contract,
    write_leakage_report,
    write_split_audit_reports,
)
from hotel_booking.regression.dataset_v2 import build_source_chronological_splits
from hotel_booking.regression.models_v2.dual_model_search import build_pipeline_from_registry
from hotel_booking.regression.preprocessing_v2 import extract_v2_xy


def _make_raw_h2_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2015-07-01")
    arr_dates = [start + pd.Timedelta(days=int(d)) for d in np.linspace(10, 720, n_rows)]
    lead = rng.integers(1, 60, size=n_rows)
    months = [d.month_name() for d in arr_dates]
    return pd.DataFrame(
        {
            "IsCanceled": rng.integers(0, 2, size=n_rows),
            "LeadTime": lead,
            "ArrivalDateYear": [d.year for d in arr_dates],
            "ArrivalDateMonth": months,
            "ArrivalDateWeekNumber": [int(d.isocalendar().week) for d in arr_dates],
            "ArrivalDateDayOfMonth": [d.day for d in arr_dates],
            "StaysInWeekendNights": rng.integers(0, 3, size=n_rows),
            "StaysInWeekNights": rng.integers(1, 5, size=n_rows),
            "Adults": rng.integers(1, 4, size=n_rows),
            "Children": rng.integers(0, 3, size=n_rows),
            "Babies": np.zeros(n_rows, dtype=int),
            "Meal": rng.choice(["BB", "HB", "SC"], size=n_rows),
            "Country": rng.choice(["PRT", "GBR", "FRA"], size=n_rows),
            "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Direct"], size=n_rows),
            "DistributionChannel": rng.choice(["TA/TO", "Direct"], size=n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, size=n_rows),
            "PreviousCancellations": rng.integers(0, 2, size=n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 3, size=n_rows),
            "ReservedRoomType": rng.choice(["A", "D", "E"], size=n_rows),
            "AssignedRoomType": rng.choice(["A", "D", "E"], size=n_rows),
            "BookingChanges": rng.integers(0, 2, size=n_rows),
            "DepositType": rng.choice(["No Deposit", "Non Refund"], size=n_rows),
            "Agent": rng.choice([0, 9, 14, 240], size=n_rows),
            "Company": pd.NA,
            "DaysInWaitingList": np.zeros(n_rows, dtype=int),
            "CustomerType": rng.choice(["Transient", "Transient-Party"], size=n_rows),
            "ADR": np.round(rng.uniform(75.0, 210.0, size=n_rows), 2),
            "RequiredCarParkingSpaces": rng.integers(0, 2, size=n_rows),
            "TotalOfSpecialRequests": rng.integers(0, 3, size=n_rows),
            "ReservationStatus": rng.choice(["Check-Out", "Canceled"], size=n_rows),
            "ReservationStatusDate": [
                (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d") for d in arr_dates
            ],
        }
    )


def _make_v2_sorted_df(n_rows: int = 100, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [pd.Timestamp("2015-07-01") + pd.Timedelta(days=int(d)) for d in range(n_rows * 6)]
    chosen = sorted(rng.choice(dates, size=n_rows, replace=False))
    return pd.DataFrame(
        {
            "date": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in chosen],
            "LeadTime": rng.integers(1, 30, size=n_rows),
            "StaysInWeekendNights": rng.integers(0, 2, size=n_rows),
            "StaysInWeekNights": rng.integers(1, 4, size=n_rows),
            "Adults": rng.integers(1, 3, size=n_rows),
            "Children": rng.integers(0, 2, size=n_rows),
            "Babies": np.zeros(n_rows, dtype=int),
            "PreviousCancellations": np.zeros(n_rows, dtype=int),
            "PreviousBookingsNotCanceled": np.zeros(n_rows, dtype=int),
            "Meal": rng.choice(["BB", "HB"], size=n_rows),
            "MarketSegment": rng.choice(["Online TA", "Direct"], size=n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, size=n_rows),
            "ReservedRoomType": rng.choice(["A", "D"], size=n_rows),
            "Agent": rng.choice([0, 9, 14], size=n_rows),
            "CustomerType": rng.choice(["Transient", "Transient-Party"], size=n_rows),
            "ADR": np.round(rng.uniform(80.0, 200.0, size=n_rows), 2),
        }
    )


def test_source_feature_contract_drops_deposit_type_and_preserves_extra_cols() -> None:
    raw = _make_raw_h2_df(n_rows=40, seed=1)
    assert "DepositType" in REGRESSION_LEAKAGE_COLUMNS
    selected = select_features_for_contract(raw, feature_contract="source", task="regression")
    assert "DepositType" not in selected.columns
    assert "IsCanceled" not in selected.columns
    assert "ADR" not in selected.columns
    expected_extras = {
        "Country",
        "DistributionChannel",
        "RequiredCarParkingSpaces",
        "TotalOfSpecialRequests",
    }
    assert expected_extras.issubset(set(selected.columns))


def test_build_source_chronological_splits_enforces_embargo_and_writes_reports(
    tmp_path: Path,
) -> None:
    raw = _make_raw_h2_df(n_rows=120, seed=3)
    X_tr, X_te, y_tr, y_te, meta = build_source_chronological_splits(
        raw,
        grouping_mode="source",
        feature_contract="source",
        leakage_mode="strict",
        leakage_report_dir=tmp_path,
    )
    assert "DepositType" not in X_tr.columns
    assert meta["leakage_audit"]["overall_status"] in ("PASS", "WARN")
    assert (tmp_path / "leakage_report.json").exists()
    assert (tmp_path / "leakage_report.md").exists()
    assert (tmp_path / "regression_split_audit.json").exists()

    tr_book = booking_dates_from_features(X_tr)
    te_book = booking_dates_from_features(X_te)
    tr_chk = checkout_dates_from_features(X_tr)
    assert tr_book is not None and te_book is not None and tr_chk is not None
    cutoff = te_book.min()
    assert (tr_book < cutoff).all()
    assert (tr_chk < cutoff).all()
    assert len(y_tr) == len(X_tr) and len(y_te) == len(X_te)


def test_causal_otb_priors_target_enc_clipper_and_canary_invariance() -> None:
    raw = _make_raw_h2_df(n_rows=90, seed=9)
    otb_a = CausalBookingPaceTransformer(enabled=True).fit(raw.iloc[:70])
    otb_b = CausalBookingPaceTransformer(enabled=True).fit(
        raw.iloc[:70].assign(IsCanceled=1, ADR=9999.0)
    )
    feat_a = otb_a.transform(raw.iloc[70:])
    feat_b = otb_b.transform(raw.iloc[70:])
    np.testing.assert_allclose(
        feat_a["otb_arrival_date_count"].to_numpy(),
        feat_b["otb_arrival_date_count"].to_numpy(),
    )

    pri = SettledSeasonPriorTransformer(enabled=True, n_splits=3)
    pri_tr = pri.fit_transform(raw.iloc[:70], raw.iloc[:70]["ADR"])
    pri_te = pri.transform(raw.iloc[70:])
    assert "season_prior_month_mean" in pri_tr.columns
    assert "season_prior_month_mean" in pri_te.columns

    te = FoldSafeTargetEncoder(cols=("Agent", "Country"), n_splits=3)
    te_tr = te.fit_transform(raw.iloc[:70], raw.iloc[:70]["ADR"])
    te_te = te.transform(raw.iloc[70:])
    assert "Agent__te_mean" in te_tr.columns and "Country__te_mean" in te_te.columns

    # QuantileClipper must protect ArrivalDaysSinceStart from clipping
    trend_df = pd.DataFrame(
        {
            "ArrivalDaysSinceStart": [0.0, 100.0, 200.0, 300.0],
            "LeadTime": [10.0, 20.0, 30.0, 40.0],
        }
    )
    clip = QuantileClipper(lower=0.25, upper=0.75).fit(trend_df)
    out = clip.transform(pd.DataFrame({"ArrivalDaysSinceStart": [900.0], "LeadTime": [900.0]}))
    assert out[0, 0] == 900.0
    assert out[0, 1] < 900.0

    # Canary invariance test
    v2_df = _make_v2_sorted_df(n_rows=80, seed=12)
    X, y = extract_v2_xy(v2_df)
    canary = run_canary_invariance_check(
        lambda: build_pipeline_from_registry("huber", {}),
        X.iloc[:60],
        y.iloc[:60],
        X.iloc[60:],
        y.iloc[60:],
    )
    assert canary["status"] == "PASS"


def test_negative_leakage_injection_raises_strict_and_fails_report(tmp_path: Path) -> None:
    df = _make_v2_sorted_df(n_rows=80, seed=21)
    X, y = extract_v2_xy(df)
    X_tr = X.iloc[:60].copy().reset_index(drop=True)
    y_tr = y.iloc[:60].copy().reset_index(drop=True)
    X_te = X.iloc[60:].copy().reset_index(drop=True)
    y_te = y.iloc[60:].copy().reset_index(drop=True)

    # 1. Inject DepositType / IsCanceled -> FAIL under BOTH source and v2 contracts
    for bad_col, val in [("DepositType", "Non Refund"), ("IsCanceled", 1), ("ADR", 120.0)]:
        with pytest.raises(LeakageViolationError, match="feature_contract"):
            run_leakage_checks(
                X_tr.assign(**{bad_col: val}),
                X_te.assign(**{bad_col: val}),
                y_tr,
                y_te,
                feature_contract="source",
                split_mode="source",
                enforce_mode="strict",
            )

    # 2. Inject duplicate booking-key row across train and test -> strict FAIL
    X_te_dup = X_te.copy()
    X_te_dup.iloc[0] = X_tr.iloc[0]
    with pytest.raises(LeakageViolationError, match="train_test_group_disjoint"):
        run_leakage_checks(
            X_tr,
            X_te_dup,
            y_tr,
            y_te,
            feature_contract="v2",
            split_mode="source",
            grouping_mode="v2",
            enforce_mode="strict",
        )
    rep = run_leakage_checks(
        X_tr,
        X_te_dup,
        y_tr,
        y_te,
        feature_contract="v2",
        split_mode="source",
        grouping_mode="v2",
        enforce_mode="report_only",
    )
    assert rep["overall_status"] == "FAIL"
    written = write_leakage_report(rep, tmp_path)
    assert written["markdown"].exists()
    assert "FAIL" in written["markdown"].read_text(encoding="utf-8")

    # 3. Inject group overlap across CV folds under group_kfold -> strict FAIL
    bad_folds = [
        (np.arange(0, 40), np.array([0, 41, 42, 43])),
    ]
    with pytest.raises(LeakageViolationError, match="cv_folds_disjoint_and_embargo"):
        run_leakage_checks(
            X_tr,
            X_te,
            y_tr,
            y_te,
            folds=bad_folds,
            feature_contract="v2",
            cv_mode="group_kfold",
            enforce_mode="strict",
        )

    # 4. Chronological/embargo violation fails under split_mode="source", WARNs under "v2"
    X_tr_late = X.iloc[10:60:2].copy().reset_index(drop=True)
    X_te_early = X.iloc[11:61:2].copy().reset_index(drop=True)
    with pytest.raises(LeakageViolationError, match="split_chronology_and_embargo"):
        run_leakage_checks(
            X_tr_late,
            X_te_early,
            y.iloc[10:60:2].reset_index(drop=True),
            y.iloc[11:61:2].reset_index(drop=True),
            feature_contract="v2",
            split_mode="source",
            enforce_mode="strict",
        )
    warn_rep = run_leakage_checks(
        X_tr_late,
        X_te_early,
        y.iloc[10:60:2].reset_index(drop=True),
        y.iloc[11:61:2].reset_index(drop=True),
        feature_contract="v2",
        split_mode="v2",
        enforce_mode="strict",
    )
    assert warn_rep["overall_status"] == "WARN"


def test_forward_chaining_embargo_and_split_audit_reports(tmp_path: Path) -> None:
    df = _make_v2_sorted_df(n_rows=100, seed=4)
    X, y = extract_v2_xy(df)
    groups = near_duplicate_groups(X, grouping_mode="v2")
    dates = booking_dates_from_features(X)
    chk = checkout_dates_from_features(X)
    splitter = ForwardChainingSplit(
        dates, n_splits=3, checkout_dates=chk, min_train_checkout_days=60
    )
    folds = list(splitter.split(X, y, groups))
    assert len(folds) >= 2
    for tr_idx, va_idx in folds:
        va_min = dates.iloc[va_idx].min()
        assert (dates.iloc[tr_idx] < va_min).all()
        assert (chk.iloc[tr_idx] < va_min).all()

    audit = compute_split_audit(
        X, X.iloc[:80], X.iloc[80:], n_splits=3, min_train_checkout_days=0, split_mode="source"
    )
    paths = write_split_audit_reports(audit, tmp_path)
    assert paths["json"].exists() and paths["csv"].exists()


def test_cli_leakage_audit_and_regression_v2_source_triggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _make_raw_h2_df(n_rows=100, seed=77)
    data_path = tmp_path / "synthetic_h2.csv"
    raw.to_csv(data_path, index=False)

    audit_dir = tmp_path / "audit_out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "hotel-booking",
            "leakage-audit",
            "--data",
            str(data_path),
            "--split-mode",
            "source",
            "--grouping-mode",
            "source",
            "--feature-contract",
            "source",
            "--leakage-mode",
            "strict",
            "--output-dir",
            str(audit_dir),
        ],
    )
    rc = cli_main()
    assert rc == 0
    assert (audit_dir / "leakage_report.json").exists()
    assert (audit_dir / "leakage_report.md").exists()

    reg_dir = tmp_path / "reg_out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "hotel-booking",
            "regression-v2",
            "--data",
            str(data_path),
            "--models",
            "hgbr,huber,mlp_numpy,log_trend_xgb",
            "--ensemble",
            "shrunk_l1_blend",
            "--split-mode",
            "source",
            "--cv-mode",
            "forward_chaining",
            "--grouping-mode",
            "source",
            "--feature-contract",
            "source",
            "--leakage-mode",
            "strict",
            "--n-splits",
            "2",
            "--use-otb",
            "--use-season-priors",
            "--recency-half-life",
            "180",
            "--output-dir",
            str(reg_dir),
        ],
    )
    rc2 = cli_main()
    capsys.readouterr()
    assert rc2 == 0
    summary = json.loads((reg_dir / "regression_v2_summary.json").read_text(encoding="utf-8"))
    assert summary["flags"]["split_mode"] == "source"
    assert summary["flags"]["feature_contract"] == "source"
    assert summary["ensemble"]["strategy"] == "shrunk_l1_blend"
    assert (reg_dir / "leakage_report.md").exists()
