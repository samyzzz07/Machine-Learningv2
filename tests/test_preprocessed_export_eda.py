"""Tests for exporting preprocessed clustering CSVs and running EDA on them."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from hotel_booking.clustering.preprocessing.data_loader import (
    export_preprocessed_csv,
    load_real_data_splits,
)
from hotel_booking.data import EDA


def _synthetic_phase1_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        {
            "LeadTime": rng.integers(0, 250, n),
            "StaysInWeekendNights": rng.integers(0, 3, n),
            "StaysInWeekNights": rng.integers(1, 6, n),
            "Adults": rng.integers(1, 4, n),
            "Children": rng.choice([0.0, 1.0, np.nan], size=n),
            "Babies": rng.integers(0, 2, n),
            "PreviousCancellations": rng.integers(0, 2, n),
            "PreviousBookingsNotCanceled": rng.integers(0, 3, n),
            "TotalOfSpecialRequests": rng.integers(0, 4, n),
            "ADR": rng.uniform(50.0, 250.0, n),
            "MarketSegment": rng.choice(["Online TA", "Direct", "Corporate"], size=n),
            "DepositType": rng.choice(["No Deposit", "Non Refund"], size=n),
            "Meal": rng.choice(["BB", "HB", "SC"], size=n),
            "ReservedRoomType": rng.choice(["A", "D", "E"], size=n),
            "IsCanceled": rng.integers(0, 2, n),
            "date": pd.date_range("2016-01-01", periods=n, freq="D").astype(str),
        }
    )


def test_export_preprocessed_csv_writes_named_finite_features(tmp_path) -> None:
    input_csv = tmp_path / "cleaned.csv"
    output_csv = tmp_path / "preprocessed.csv"
    _synthetic_phase1_df(100).to_csv(input_csv, index=False)

    df_out, saved_path = export_preprocessed_csv(
        input_csv,
        output_csv,
        split="all",
        use_adr=False,
        use_log=True,
        cat_mode="none",
    )

    assert saved_path == output_csv
    assert output_csv.is_file()
    reloaded = pd.read_csv(output_csv)
    assert list(reloaded.columns) == ["HasWeekend", "HasSpecialReq", "LeadTime", "TotalNights"]
    assert len(reloaded) == 100
    assert reloaded.isna().sum().sum() == 0
    assert np.allclose(reloaded.to_numpy(), df_out.to_numpy())


def test_load_real_data_splits_optionally_saves_preprocessed_csv(tmp_path) -> None:
    input_csv = tmp_path / "cleaned.csv"
    output_csv = tmp_path / "saved_from_splits.csv"
    _synthetic_phase1_df(60).to_csv(input_csv, index=False)

    splits = load_real_data_splits(
        input_csv,
        use_adr=True,
        use_log=True,
        cat_mode="reduced",
        save_preprocessed_path=output_csv,
    )

    assert output_csv.is_file()
    reloaded = pd.read_csv(output_csv)
    assert reloaded.shape == splits.X_all.shape
    assert np.allclose(reloaded.to_numpy(), splits.X_all)


def test_eda_runs_on_preprocessed_csv(tmp_path) -> None:
    input_csv = tmp_path / "cleaned.csv"
    preprocessed_csv = tmp_path / "preprocessed.csv"
    eda_out = tmp_path / "eda_out"
    eda_out.mkdir()
    _synthetic_phase1_df(80).to_csv(input_csv, index=False)

    export_preprocessed_csv(input_csv, preprocessed_csv)

    raw = pd.read_csv(preprocessed_csv, keep_default_na=False, na_values=[], low_memory=False)
    clean = EDA.load_dataset(preprocessed_csv)

    EDA.missing_values(clean, raw, eda_out, show=False)
    EDA.duplicates(clean, eda_out, show=False)
    EDA.data_types(clean, raw)
    EDA.outliers(clean, eda_out, show=False)
    EDA.formats(raw)
    EDA.typos(clean)
    EDA.skewness(clean, eda_out, show=False)

    for filename in (
        "01_missing_values.png",
        "02_duplicates.png",
        "03_distributions.png",
        "04_skewness.png",
        "06_boxplots.png",
        "outliers_iqr.csv",
        "skewness.csv",
    ):
        assert (eda_out / filename).is_file()
