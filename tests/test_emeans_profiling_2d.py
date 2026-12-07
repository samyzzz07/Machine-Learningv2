"""Unit tests for the standalone 2D PCA E-Means profiling script (`profile_emeans_2d.py`)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hotel_booking.clustering.profile_emeans_2d import run_emeans_2d_profiling


def _synthetic_phase1_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(31)
    return pd.DataFrame(
        {
            "LeadTime": rng.integers(0, 220, n),
            "StaysInWeekendNights": rng.choice([0, 0, 1, 2], size=n),
            "StaysInWeekNights": rng.integers(1, 5, n),
            "Adults": rng.integers(1, 4, n),
            "Children": rng.choice([0.0, 1.0, np.nan], size=n),
            "Babies": rng.integers(0, 2, n),
            "PreviousCancellations": rng.integers(0, 2, n),
            "PreviousBookingsNotCanceled": rng.integers(0, 3, n),
            "TotalOfSpecialRequests": rng.choice([0, 0, 1, 2], size=n),
            "IsRepeatedGuest": rng.integers(0, 2, n),
            "RequiredCarParkingSpaces": rng.integers(0, 2, n),
            "BookingChanges": rng.integers(0, 3, n),
            "ADR": rng.uniform(60.0, 220.0, n),
            "MarketSegment": rng.choice(["Online TA", "Direct", "Corporate"], size=n),
            "DistributionChannel": rng.choice(["TA/TO", "Direct", "Corporate"], size=n),
            "DepositType": rng.choice(["No Deposit", "Non Refund"], size=n),
            "Meal": rng.choice(["BB", "HB", "SC"], size=n),
            "ReservedRoomType": rng.choice(["A", "D", "E"], size=n),
            "CustomerType": rng.choice(["Transient", "Contract"], size=n),
            "IsCanceled": rng.integers(0, 2, n),
            "date": pd.date_range("2016-01-01", periods=n, freq="D").astype(str),
        }
    )


def test_run_emeans_2d_profiling_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "phase1.csv"
    _synthetic_phase1_df(300).to_csv(csv_path, index=False)

    out_dir = tmp_path / "emeans_2d_out"
    res = run_emeans_2d_profiling(
        n_clusters=4,
        max_epochs=4,
        data_path=csv_path,
        output_dir=out_dir,
    )

    assert res["metrics"]["space"] == "2D_PCA"
    assert res["metrics"]["n_clusters"] == 4
    assert len(res["profile"]) == 4
    assert len(res["geometry"]) == 4
    assert len(res["medoids"]) == 4
    assert res["centroid_distances"].shape == (4, 4)

    saved = joblib.load(out_dir / "emeans_2d_model.pkl")
    assert "pipeline" in saved
    assert saved["pipeline"].named_steps["pca"].n_components == 2

    expected_files = [
        "emeans_2d_model.pkl",
        "emeans_2d_metrics.csv",
        "emeans_2d_numeric_profiles.csv",
        "emeans_2d_centroid_geometry.csv",
        "emeans_2d_centroid_distance_matrix.csv",
        "emeans_2d_cluster_medoids.csv",
        "emeans_2d_categorical_profiles.csv",
        "emeans_2d_train_vs_val_stability.csv",
        "emeans_2d_profile_summary.md",
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    expected_figs = [
        "00_2d_pca_emeans_voronoi_and_convergence.png",
        "01_feature_heatmap_zscore.png",
        "02_posthoc_cancel_and_adr.png",
        "03_numeric_distributions.png",
        "04_categorical_composition.png",
        "05_train_vs_val_shares.png",
        "06_emeans_loss_and_centroid_distances.png",
    ]
    for fig in expected_figs:
        assert (out_dir / "figures" / fig).is_file(), f"Missing figure {fig}"
