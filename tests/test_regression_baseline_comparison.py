"""Deterministic tests for the baseline ADR regression CV comparison pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_booking.regression.baseline_comparison import (
    DEFAULT_CSV_FILENAME,
    DEFAULT_JSON_FILENAME,
    DEFAULT_MD_FILENAME,
    DEFAULT_SPLIT_FILENAME,
    build_baseline_models,
    get_or_create_split,
    run_baseline_comparison,
)


def make_synthetic_cleaned_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create a lightweight synthetic stand-in for H2_cleaned.csv."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-07-01", periods=n_rows, freq="3D").strftime("%Y-%m-%d")
    lead_time = rng.integers(0, 250, size=n_rows)
    weekend = rng.integers(0, 3, size=n_rows)
    week = rng.integers(1, 6, size=n_rows)
    adults = rng.integers(1, 4, size=n_rows)
    children = rng.choice([0, 1, 2], size=n_rows, p=[0.75, 0.2, 0.05])
    babies = rng.choice([0, 1], size=n_rows, p=[0.95, 0.05])
    room_types = rng.choice(["A", "B", "D", "E"], size=n_rows, p=[0.5, 0.2, 0.2, 0.1])
    countries = rng.choice(["PRT", "FRA", "GBR", "ESP", "DEU", "RARE1"], size=n_rows)
    agents = rng.choice([0, 9, 14, 240, 999], size=n_rows)

    room_bonus = np.where(room_types == "E", 40.0, np.where(room_types == "D", 20.0, 0.0))
    adr = (
        60.0
        + 18.0 * adults
        + 10.0 * children
        + 0.08 * lead_time
        + room_bonus
        + rng.normal(0.0, 6.0, size=n_rows)
    )
    adr = np.maximum(adr, 5.0)
    # Include zero-ADR rows so ADR == 0 stratification is exercised.
    adr[:6] = 0.0

    return pd.DataFrame(
        {
            "date": dates,
            "LeadTime": lead_time,
            "StaysInWeekendNights": weekend,
            "StaysInWeekNights": week,
            "Adults": adults,
            "Children": children,
            "Babies": babies,
            "PreviousCancellations": rng.choice([0, 1], size=n_rows, p=[0.9, 0.1]),
            "PreviousBookingsNotCanceled": rng.choice([0, 1, 2], size=n_rows, p=[0.85, 0.1, 0.05]),
            "Meal": rng.choice(["BB", "HB", "SC"], size=n_rows),
            "Country": countries,
            "MarketSegment": rng.choice(["Online TA", "Direct", "Corporate"], size=n_rows),
            "DistributionChannel": rng.choice(["TA/TO", "Direct", "Corporate"], size=n_rows),
            "IsRepeatedGuest": rng.choice([0, 1], size=n_rows, p=[0.9, 0.1]),
            "ReservedRoomType": room_types,
            "DepositType": rng.choice(["No Deposit", "Non Refund"], size=n_rows, p=[0.9, 0.1]),
            "Agent": agents,
            "CustomerType": rng.choice(["Transient", "Transient-Party", "Contract"], size=n_rows),
            "ADR": np.round(adr, 2),
            # Forbidden columns present in H2_cleaned.csv; must remain excluded by V1 get_xy().
            "IsCanceled": rng.choice([0, 1], size=n_rows),
            "AssignedRoomType": room_types,
            "BookingChanges": rng.integers(0, 3, size=n_rows),
            "DaysInWaitingList": np.zeros(n_rows, dtype=int),
            "RequiredCarParkingSpaces": np.zeros(n_rows, dtype=int),
            "TotalOfSpecialRequests": rng.integers(0, 3, size=n_rows),
            "ReservationStatus": rng.choice(["Check-Out", "Canceled"], size=n_rows),
            "ReservationStatusDate": dates,
        }
    )


def test_split_is_reproducible_persisted_and_validated(tmp_path: Path) -> None:
    df = make_synthetic_cleaned_df(100)
    data_path = tmp_path / "cleaned.csv"
    df.to_csv(data_path, index=False)
    split_path = tmp_path / DEFAULT_SPLIT_FILENAME

    split1 = get_or_create_split(
        df["ADR"], split_path, test_size=0.2, seed=42, dataset_path=data_path
    )
    assert split_path.is_file()
    assert split1["n_train"] == 80
    assert split1["n_test"] == 20
    assert split1["stratify"] == "ADR == 0"
    assert set(split1["train_indices"]).isdisjoint(split1["test_indices"])
    assert len(set(split1["train_indices"]) | set(split1["test_indices"])) == 100

    # Re-loading reuses the exact same indices.
    split2 = get_or_create_split(
        df["ADR"], split_path, test_size=0.2, seed=42, dataset_path=data_path
    )
    assert split2["train_indices"] == split1["train_indices"]
    assert split2["test_indices"] == split1["test_indices"]

    # Mismatched row count or seed fails clearly.
    with pytest.raises(ValueError, match="rows"):
        get_or_create_split(df["ADR"].iloc[:-1], split_path, test_size=0.2, seed=42)
    with pytest.raises(ValueError, match="random_state"):
        get_or_create_split(df["ADR"], split_path, test_size=0.2, seed=99)


def test_baseline_comparison_runs_all_six_models_and_saves_artifacts(tmp_path: Path) -> None:
    df = make_synthetic_cleaned_df(120)
    data_path = tmp_path / "cleaned.csv"
    df.to_csv(data_path, index=False)
    results_dir = tmp_path / "results"

    report = run_baseline_comparison(
        data_path=data_path,
        results_dir=results_dir,
        cv_folds=5,
        seed=42,
    )

    expected_models = set(build_baseline_models(seed=42).keys())
    assert expected_models == {
        "DummyRegressor",
        "LinearRegression",
        "Ridge",
        "DecisionTreeRegressor",
        "RandomForestRegressor",
        "GradientBoostingRegressor",
    }

    summary = pd.read_csv(results_dir / DEFAULT_CSV_FILENAME)
    assert set(summary["model"]) == expected_models
    assert list(summary["cv_rmse_mean"]) == sorted(summary["cv_rmse_mean"])
    metric_cols = (
        "cv_rmse_mean",
        "cv_rmse_std",
        "cv_mae_mean",
        "cv_mae_std",
        "cv_r2_mean",
        "cv_r2_std",
    )
    for col in metric_cols:
        assert np.isfinite(summary[col]).all()

    assert (results_dir / DEFAULT_SPLIT_FILENAME).is_file()
    assert (results_dir / DEFAULT_JSON_FILENAME).is_file()
    assert (results_dir / DEFAULT_MD_FILENAME).is_file()

    saved_json = json.loads((results_dir / DEFAULT_JSON_FILENAME).read_text(encoding="utf-8"))
    assert saved_json["preprocessing_version"] == "v1"
    assert saved_json["preprocessing_defaults"] == {"scale_numeric": False, "min_frequency": 10}
    assert saved_json["cv_protocol"]["n_splits"] == 5
    assert saved_json["cv_protocol"]["preprocessing_fitted_inside_fold"] is True
    assert saved_json["cv_protocol"]["hyperparameter_tuning"] is False
    assert saved_json["cv_protocol"]["test_set_evaluated"] is False
    assert len(saved_json["fold_details"]["Ridge"]["fold_rmse"]) == 5
    assert report["split_summary"]["n_train"] == 96
    assert report["split_summary"]["n_test"] == 24


def test_held_out_test_set_is_completely_untouched(tmp_path: Path) -> None:
    df = make_synthetic_cleaned_df(120)
    clean_csv = tmp_path / "clean.csv"
    df.to_csv(clean_csv, index=False)

    res_clean = tmp_path / "res_clean"
    report_clean = run_baseline_comparison(
        data_path=clean_csv,
        results_dir=res_clean,
        cv_folds=5,
        seed=42,
    )

    # Poison every held-out test row's target and categorical values, keeping train rows identical.
    split_payload = json.loads((res_clean / DEFAULT_SPLIT_FILENAME).read_text(encoding="utf-8"))
    test_idx = split_payload["test_indices"]

    poisoned_df = df.copy()
    poisoned_df.loc[test_idx, "ADR"] = 1_000_000.0
    poisoned_df.loc[test_idx, "LeadTime"] = 999_999
    poisoned_df.loc[test_idx, "Country"] = "TEST_ONLY_COUNTRY"
    poisoned_csv = tmp_path / "poisoned.csv"
    poisoned_df.to_csv(poisoned_csv, index=False)

    # Reuse the exact same train/test indices without dataset-hash check (since test rows changed).
    res_poisoned = tmp_path / "res_poisoned"
    res_poisoned.mkdir()
    split_copy = dict(split_payload)
    split_copy["dataset_sha256"] = None
    split_copy_path = res_poisoned / DEFAULT_SPLIT_FILENAME
    split_copy_path.write_text(json.dumps(split_copy), encoding="utf-8")

    report_poisoned = run_baseline_comparison(
        data_path=poisoned_csv,
        results_dir=res_poisoned,
        split_path=split_copy_path,
        cv_folds=5,
        seed=42,
    )

    for model_name in build_baseline_models(seed=42):
        assert np.allclose(
            report_clean["fold_details"][model_name]["fold_rmse"],
            report_poisoned["fold_details"][model_name]["fold_rmse"],
        )
        assert np.allclose(
            report_clean["fold_details"][model_name]["fold_mae"],
            report_poisoned["fold_details"][model_name]["fold_mae"],
        )
        assert np.allclose(
            report_clean["fold_details"][model_name]["fold_r2"],
            report_poisoned["fold_details"][model_name]["fold_r2"],
        )


def test_baseline_comparison_is_reproducible_across_runs(tmp_path: Path) -> None:
    df = make_synthetic_cleaned_df(100)
    data_path = tmp_path / "cleaned.csv"
    df.to_csv(data_path, index=False)

    r1 = run_baseline_comparison(data_path=data_path, results_dir=tmp_path / "run1", seed=42)
    r2 = run_baseline_comparison(data_path=data_path, results_dir=tmp_path / "run2", seed=42)

    df1 = pd.DataFrame(r1["summary"]).sort_values("model").reset_index(drop=True)
    df2 = pd.DataFrame(r2["summary"]).sort_values("model").reset_index(drop=True)
    for col in ("cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_r2_mean"):
        assert np.allclose(df1[col], df2[col])
