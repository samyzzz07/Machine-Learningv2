from __future__ import annotations

import numpy as np
import pandas as pd

from hotel_booking.regression.models_v2.catboost_baseline import (
    CATBOOST_BASELINE_PARAMS,
    build_catboost_baseline_pipeline,
    predict_catboost_adr,
)
from hotel_booking.regression.models_v2.cv_utils import run_v2_cv
from hotel_booking.regression.preprocessing_v2 import V2_CATEGORICAL_FEATURES, extract_v2_xy


def _make_synthetic_v2_df(n_rows: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-07-01", periods=790, freq="D")
    chosen = rng.choice(dates, size=n_rows, replace=True)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(chosen).strftime("%Y-%m-%d"),
            "LeadTime": rng.integers(0, 180, size=n_rows),
            "StaysInWeekendNights": rng.integers(0, 3, size=n_rows),
            "StaysInWeekNights": rng.integers(1, 5, size=n_rows),
            "Adults": rng.integers(1, 4, size=n_rows),
            "Children": rng.integers(0, 3, size=n_rows),
            "Babies": rng.integers(0, 2, size=n_rows),
            "PreviousCancellations": rng.integers(0, 2, size=n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 3, size=n_rows),
            "Meal": rng.choice(["BB", "HB", "SC"], size=n_rows),
            "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Direct"], size=n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, size=n_rows),
            "ReservedRoomType": rng.choice(["A", "D", "E"], size=n_rows),
            "Agent": rng.choice([0, 9, 14, 240], size=n_rows),
            "CustomerType": rng.choice(["Transient", "Transient-Party"], size=n_rows),
            "ADR": rng.uniform(60.0, 210.0, size=n_rows).round(2),
        }
    )


def test_catboost_baseline_pipeline_configuration() -> None:
    pipe = build_catboost_baseline_pipeline()
    params = pipe.named_steps["model"].get_params()
    assert params["loss_function"] == "RMSE"
    assert params["cat_features"] == list(V2_CATEGORICAL_FEATURES)
    assert params["random_seed"] == 42
    assert params["allow_writing_files"] is False


def test_catboost_baseline_cv_and_hybrid_inference() -> None:
    df = _make_synthetic_v2_df(n_rows=80, seed=11)
    X, y = extract_v2_xy(df)

    # Use tiny iteration budget in synthetic unit test for fast execution.
    def _fast_factory():
        return build_catboost_baseline_pipeline({"iterations": 20})

    summary = run_v2_cv(
        _fast_factory,
        X,
        y,
        model_name="CatBoostRegressor",
        model_params=CATBOOST_BASELINE_PARAMS,
        n_splits=2,
        random_state=42,
    )
    assert summary["cv_protocol"]["n_splits"] == 2
    assert summary["cv_protocol"]["test_set_accessed"] is False
    assert len(summary["folds"]["val_rmse"]) == 2
    assert np.isfinite(summary["metrics"]["val_rmse_mean"])
    assert np.isfinite(summary["metrics"]["train_rmse_mean"])

    fitted = _fast_factory().fit(X.iloc[:60], y.iloc[:60])
    X_pred = X.iloc[60:64].copy().reset_index(drop=True)
    X_pred.loc[0, "MarketSegment"] = "Complementary"
    X_pred.loc[1, "StaysInWeekendNights"] = 0
    X_pred.loc[1, "StaysInWeekNights"] = 0
    X_pred.loc[2, "MarketSegment"] = "Online TA"
    X_pred.loc[3, "MarketSegment"] = "Direct"

    preds = predict_catboost_adr(X_pred, fitted)
    assert preds[0] == 0.0
    assert preds[1] == 0.0
    assert preds[2] > 0.0
    assert preds[3] > 0.0
