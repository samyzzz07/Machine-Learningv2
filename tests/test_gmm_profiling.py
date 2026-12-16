"""Unit tests for the standalone GMM profiling script (`profile_gmm.py`)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    build_preprocessor,
    load_phase1_data,
)
from hotel_booking.clustering.profile_gmm import (
    _extract_full_covariances,
    run_gmm_profiling,
)


def _synthetic_phase1_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(7)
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
def test_extract_full_covariances_all_types(cov_type: str) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 4))
    gmm = GaussianMixture(n_components=3, covariance_type=cov_type, random_state=42).fit(X)
    covs = _extract_full_covariances(gmm)
    assert covs.shape == (3, 4, 4)
    for k in range(3):
        assert np.allclose(covs[k], covs[k].T)


def test_run_gmm_profiling_pipeline_artifact(tmp_path: Path) -> None:
    csv_path = tmp_path / "phase1.csv"
    _synthetic_phase1_df(300).to_csv(csv_path, index=False)

    _, (df_train, _, _), fg = load_phase1_data(csv_path)
    features = fg.all_features

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(fg)),
            ("gmm", GaussianMixture(n_components=4, covariance_type="tied", random_state=42)),
        ]
    )
    pipe.fit(df_train[features])

    model_path = tmp_path / "gmm_optuna_model.pkl"
    joblib.dump(
        {
            "pipeline": pipe,
            "feature_names": features,
            "best_params": {"n_components": 4, "covariance_type": "tied"},
            "use_adr": False,
        },
        model_path,
    )

    out_dir = tmp_path / "profiling_out"
    res = run_gmm_profiling(model_path=model_path, data_path=csv_path, output_dir=out_dir)

    assert len(res["profile"]) == 4
    assert len(res["medoids"]) == 4
    assert len(res["uncertainty"]) == 4
    assert res["overlap"].shape == (4, 4)
    assert 0.0 <= res["tv_drift_train_val"] <= 1.0

    expected_files = [
        "gmm_validation_metrics.csv",
        "gmm_numeric_profiles.csv",
        "gmm_cluster_medoids.csv",
        "gmm_categorical_profiles.csv",
        "gmm_probabilistic_uncertainty.csv",
        "gmm_soft_overlap_matrix.csv",
        "gmm_train_vs_val_stability.csv",
        "gmm_profile_summary.md",
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    expected_figs = [
        "01_feature_heatmap_zscore.png",
        "02_posthoc_cancel_and_adr.png",
        "03_numeric_distributions.png",
        "04_categorical_composition.png",
        "05_train_vs_val_shares.png",
        "06_gmm_posterior_confidence.png",
        "07_gmm_2d_pca_ellipses.png",
    ]
    for fig in expected_figs:
        assert (out_dir / "figures" / fig).is_file(), f"Missing figure {fig}"


def test_run_gmm_profiling_pca_dict_artifact(tmp_path: Path) -> None:
    """Verify compatibility with gmm_tuned dict artifact (preprocessor + pca_model + model)."""
    csv_path = tmp_path / "phase1.csv"
    _synthetic_phase1_df(240).to_csv(csv_path, index=False)

    _, (df_train, _, _), fg = load_phase1_data(csv_path)
    features = fg.all_features

    prep = build_preprocessor(fg)
    X_tr = as_dense_float(prep.fit_transform(df_train[features]))
    pca = PCA(n_components=2, random_state=42).fit(X_tr)
    Z_tr = pca.transform(X_tr)
    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=42).fit(Z_tr)

    model_path = tmp_path / "best_tuned_gmm_model.pkl"
    joblib.dump(
        {
            "preprocessor": prep,
            "pca_model": pca,
            "feature_space": "pca2",
            "model": gmm,
            "feature_names": features,
            "best_params": {"n_components": 3, "covariance_type": "full", "feature_space": "pca2"},
            "use_adr": False,
        },
        model_path,
    )

    out_dir = tmp_path / "profiling_pca_out"
    res = run_gmm_profiling(model_path=model_path, data_path=csv_path, output_dir=out_dir)
    assert res["metrics"]["feature_space"] == "pca2"
    assert len(res["profile"]) == 3
    assert (out_dir / "figures" / "07_gmm_2d_pca_ellipses.png").is_file()
