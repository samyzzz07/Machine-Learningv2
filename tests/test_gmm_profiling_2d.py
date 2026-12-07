"""Unit tests for the standalone 2D PCA GMM profiling script (`profile_gmm_2d.py`)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.mixture import GaussianMixture

from hotel_booking.clustering.profile_gmm_2d import (
    _extract_2d_covariances,
    run_gmm_2d_profiling,
)


def _synthetic_phase1_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(19)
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


@pytest.mark.parametrize("cov_type", ["full", "tied", "diag", "spherical"])
def test_extract_2d_covariances_all_types(cov_type: str) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(90, 2))
    gmm = GaussianMixture(n_components=4, covariance_type=cov_type, random_state=42).fit(X)
    covs = _extract_2d_covariances(gmm)
    assert covs.shape == (4, 2, 2)
    for k in range(4):
        assert np.allclose(covs[k], covs[k].T)


def test_run_gmm_2d_profiling_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "phase1.csv"
    _synthetic_phase1_df(300).to_csv(csv_path, index=False)

    out_dir = tmp_path / "gmm_2d_out"
    res = run_gmm_2d_profiling(
        n_clusters=4,
        covariance_type="spherical",
        reg_covar=0.02,
        n_init=3,
        data_path=csv_path,
        output_dir=out_dir,
    )

    assert res["metrics"]["space"] == "2D_PCA"
    assert res["metrics"]["n_clusters"] == 4
    assert len(res["profile"]) == 4
    assert len(res["medoids"]) == 4
    assert res["overlap"].shape == (4, 4)

    saved = joblib.load(out_dir / "gmm_2d_model.pkl")
    assert "pipeline" in saved
    assert saved["pipeline"].named_steps["pca"].n_components == 2

    expected_files = [
        "gmm_2d_model.pkl",
        "gmm_2d_metrics.csv",
        "gmm_2d_numeric_profiles.csv",
        "gmm_2d_cluster_medoids.csv",
        "gmm_2d_categorical_profiles.csv",
        "gmm_2d_probabilistic_uncertainty.csv",
        "gmm_2d_soft_overlap_matrix.csv",
        "gmm_2d_train_vs_val_stability.csv",
        "gmm_2d_profile_summary.md",
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    expected_figs = [
        "00_2d_pca_gmm_clusters_ellipses.png",
        "01_feature_heatmap_zscore.png",
        "02_posthoc_cancel_and_adr.png",
        "03_numeric_distributions.png",
        "04_categorical_composition.png",
        "05_train_vs_val_shares.png",
        "06_gmm_posterior_confidence.png",
    ]
    for fig in expected_figs:
        assert (out_dir / "figures" / fig).is_file(), f"Missing figure {fig}"
