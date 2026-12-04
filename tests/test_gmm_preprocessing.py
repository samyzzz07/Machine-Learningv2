"""Tests verifying that GMM uses preprocessing from data_loader."""

import numpy as np
import pandas as pd

from hotel_booking.clustering.model.gmm import run_gmm_experiments
from hotel_booking.clustering.model.predict_gmm import predict_gmm
from hotel_booking.clustering.model.train_gmm import train_gmm
from hotel_booking.clustering.preprocessing.data_loader import (
    QuantileClipper,
    build_preprocessor,
    load_demo,
    load_phase1_data,
    validate_inputs,
)


def _synthetic_phase1_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "LeadTime": rng.integers(0, 200, n),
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


def test_gmm_uses_data_loader_preprocessor_without_rescaling(tmp_path) -> None:
    csv_path = tmp_path / "phase1.csv"
    raw_df = _synthetic_phase1_df(80)
    raw_df.to_csv(csv_path, index=False)

    df, (df_train, df_val, df_predict), feature_groups = load_phase1_data(
        csv_path, use_adr=True, use_log=True, cat_mode="reduced"
    )
    all_features = feature_groups.all_features

    preprocessor = build_preprocessor(feature_groups)
    X_train = preprocessor.fit_transform(df_train[all_features])
    X_val = preprocessor.transform(df_val[all_features])
    X_all = preprocessor.transform(df[all_features])
    adr_cap = float(df_train["ADR"].quantile(0.99))

    model_data, results, clustered = train_gmm(
        X_train,
        feature_names=all_features,
        preprocessor=preprocessor,
        X_val=X_val,
        X_full=X_all,
        use_adr=True,
        adr_cap=adr_cap,
        components=range(2, 4),
        covariance_types=("diag", "spherical"),
        output_dir=tmp_path,
    )

    assert "preprocessor" in model_data
    assert "scaler" not in model_data
    assert model_data["preprocessor"] is preprocessor
    assert "val_log_likelihood" in results.columns
    assert len(clustered) == len(df)

    # Predict on raw bookings (without pre-engineered columns)
    raw_subset = raw_df.iloc[:10].copy()
    preds_raw = predict_gmm(raw_subset, model_path=tmp_path / "best_gmm_model.pkl")
    assert len(preds_raw) == 10
    assert "Cluster" in preds_raw.columns

    # Predict on already-engineered holdout split
    preds_split = predict_gmm(df_predict, model_path=tmp_path / "best_gmm_model.pkl")
    assert len(preds_split) == len(df_predict)
    prob_cols = [c for c in preds_split.columns if c.endswith("_Probability")]
    assert len(prob_cols) == model_data["n_components"]
    assert np.allclose(preds_split[prob_cols].sum(axis=1), 1.0)


def test_gmm_demo_mode_uses_data_loader_demo_without_extra_scaler(tmp_path) -> None:
    X, meta = load_demo(n=120)
    X, _ = validate_inputs(X, meta)

    best_model, results, best_k, best_cov = run_gmm_experiments(
        X, components=range(2, 4), covariance_types=("diag",)
    )
    assert best_k in (2, 3)
    assert best_cov == "diag"
    assert not results.empty
    assert best_model.means_.shape[1] == X.shape[1]

    model_data, _, output = train_gmm(
        X,
        components=range(2, 4),
        covariance_types=("diag",),
        output_dir=tmp_path,
    )
    assert model_data["preprocessor"] is None
    assert len(output) == len(X)

    preds = predict_gmm(X[:5], model_path=tmp_path / "best_gmm_model.pkl")
    assert len(preds) == 5


def test_trial_a_features_and_train_fitted_quantile_clipper(tmp_path) -> None:
    csv_path = tmp_path / "phase1_trial_a.csv"
    raw_df = _synthetic_phase1_df(100)
    raw_df.to_csv(csv_path, index=False)

    df, (df_train, df_val, _), feature_groups = load_phase1_data(
        csv_path, use_adr=False, use_log=True, cat_mode="none"
    )

    assert feature_groups.numeric_features == [
        "LeadTime",
        "TotalNights",
        "HasWeekend",
        "HasSpecialReq",
    ]
    assert feature_groups.log_features == ["LeadTime", "TotalNights"]
    assert feature_groups.linear_features == ["HasWeekend", "HasSpecialReq"]
    assert set(df["HasWeekend"].unique()).issubset({0, 1})
    assert set(df["HasSpecialReq"].unique()).issubset({0, 1})

    preprocessor = build_preprocessor(feature_groups)
    preprocessor.fit(df_train[feature_groups.all_features])
    clipper = preprocessor.named_transformers_["num_log"].named_steps["clip"]
    assert isinstance(clipper, QuantileClipper)

    # Extreme unseen outlier in validation/new data must be capped at train p99
    extreme = df_val[feature_groups.all_features].iloc[:1].copy()
    extreme["LeadTime"] = 10_000
    extreme["TotalNights"] = 500
    capped = df_val[feature_groups.all_features].iloc[:1].copy()
    capped["LeadTime"] = clipper.upper_bounds_[0]
    capped["TotalNights"] = clipper.upper_bounds_[1]

    assert np.allclose(preprocessor.transform(extreme), preprocessor.transform(capped))
