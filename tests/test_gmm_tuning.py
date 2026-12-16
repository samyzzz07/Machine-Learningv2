"""Tests for standalone Optuna GMM tuning and tuned inference."""

import numpy as np
import pandas as pd

from hotel_booking.clustering.model.gmm_tuned import predict_tuned_gmm, tune_gmm_optuna
from hotel_booking.clustering.preprocessing.data_loader import (
    build_preprocessor,
    load_phase1_data,
)


def _synthetic_phase1_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(11)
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


def test_tune_gmm_optuna_runs_unsupervised_and_saves_reusable_artifact(tmp_path) -> None:
    csv_path = tmp_path / "phase1.csv"
    raw_df = _synthetic_phase1_df(120)
    raw_df.to_csv(csv_path, index=False)

    df, (df_train, df_val, df_predict), feature_groups = load_phase1_data(csv_path)
    all_features = feature_groups.all_features

    preprocessor = build_preprocessor(feature_groups)
    X_train = preprocessor.fit_transform(df_train[all_features])
    X_val = preprocessor.transform(df_val[all_features])
    X_predict = preprocessor.transform(df_predict[all_features])
    X_all = preprocessor.transform(df[all_features])

    result = tune_gmm_optuna(
        X_train,
        X_val,
        X_predict=X_predict,
        X_full=X_all,
        feature_names=all_features,
        preprocessor=preprocessor,
        n_trials=6,
        k_min=3,
        k_max=5,
        output_dir=tmp_path,
    )

    assert len(result["trials_df"]) == 6
    assert len(result["comparison_df"]) == 4  # baseline & tuned x (val & holdout)
    assert len(result["clustered_df"]) == len(df)
    assert (tmp_path / "gmm_optuna_trials.csv").is_file()
    assert (tmp_path / "gmm_baseline_vs_tuned.csv").is_file()
    assert (tmp_path / "gmm_tuning_summary.json").is_file()
    assert (tmp_path / "best_tuned_gmm_model.pkl").is_file()
    assert (tmp_path / "figures" / "optuna_optimization_history.png").is_file()

    # Predict on raw un-engineered Phase 1 rows using saved artifact
    preds_raw = predict_tuned_gmm(
        raw_df.iloc[:10], model_path=tmp_path / "best_tuned_gmm_model.pkl"
    )
    assert len(preds_raw) == 10
    prob_cols = [c for c in preds_raw.columns if c.endswith("_Probability")]
    assert len(prob_cols) == result["summary"]["best_params"]["n_components"]
    assert np.allclose(preds_raw[prob_cols].sum(axis=1), 1.0)
