"""Unit tests for the standalone E-Means profiling script (`profile_emeans.py`)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from hotel_booking.clustering.model.emeans_model import EMeans
from hotel_booking.clustering.preprocessing.data_loader import (
    as_dense_float,
    build_preprocessor,
    load_phase1_data,
)
from hotel_booking.clustering.profile_emeans import run_emeans_profiling


def _synthetic_phase1_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(23)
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


def test_run_emeans_profiling_pipeline_artifact(tmp_path: Path) -> None:
    csv_path = tmp_path / "phase1.csv"
    _synthetic_phase1_df(300).to_csv(csv_path, index=False)

    _, (df_train, _, _), fg = load_phase1_data(csv_path)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(fg)),
            ("emeans", EMeans(n_clusters=4, max_epochs=4, random_state=42)),
        ]
    )
    pipe.fit(df_train)

    model_path = tmp_path / "emeans_optuna_model.pkl"
    joblib.dump(pipe, model_path)

    out_dir = tmp_path / "emeans_prof_out"
    res = run_emeans_profiling(model_path=model_path, data_path=csv_path, output_dir=out_dir)

    assert res["metrics"]["n_clusters"] == 4
    assert len(res["profile"]) == 4
    assert len(res["geometry"]) == 4
    assert len(res["medoids"]) == 4
    assert res["centroid_distances"].shape == (4, 4)
    assert 0.0 <= res["tv_drift_train_val"] <= 1.0

    expected_files = [
        "emeans_validation_metrics.csv",
        "emeans_numeric_profiles.csv",
        "emeans_centroid_geometry.csv",
        "emeans_centroid_distance_matrix.csv",
        "emeans_cluster_medoids.csv",
        "emeans_categorical_profiles.csv",
        "emeans_train_vs_val_stability.csv",
        "emeans_profile_summary.md",
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    expected_figs = [
        "01_feature_heatmap_zscore.png",
        "02_posthoc_cancel_and_adr.png",
        "03_numeric_distributions.png",
        "04_categorical_composition.png",
        "05_train_vs_val_shares.png",
        "06_emeans_loss_and_centroid_distances.png",
        "07_emeans_2d_pca_and_convergence.png",
    ]
    for fig in expected_figs:
        assert (out_dir / "figures" / fig).is_file(), f"Missing figure {fig}"


def test_run_emeans_profiling_bare_estimator_artifact(tmp_path: Path) -> None:
    """Verify compatibility with bare `best_emeans_model.pkl` estimator format."""
    csv_path = tmp_path / "phase1.csv"
    _synthetic_phase1_df(300).to_csv(csv_path, index=False)

    _, (df_train, _, _), fg = load_phase1_data(csv_path)
    prep = build_preprocessor(fg)
    X_tr = as_dense_float(prep.fit_transform(df_train[fg.all_features]))
    em = EMeans(n_clusters=3, max_epochs=4, random_state=42).fit(X_tr)

    model_path = tmp_path / "best_emeans_model.pkl"
    joblib.dump(em, model_path)

    out_dir = tmp_path / "emeans_bare_out"
    res = run_emeans_profiling(model_path=model_path, data_path=csv_path, output_dir=out_dir)
    assert res["metrics"]["n_clusters"] == 3
    assert len(res["profile"]) == 3
    assert (out_dir / "emeans_profile_summary.md").is_file()
