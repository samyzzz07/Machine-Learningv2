from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline

from hotel_booking.regression.models_v2.ensembles import (
    L1SimplexBlender,
    MedianVotingRegressor,
    OOFStackingRegressor,
    ShrunkL1SimplexBlender,
    TrimmedMeanVotingRegressor,
    WeightedAverageRegressor,
    choose_promotion,
    ensemble_family_bucket,
    select_diverse_ensemble_pool,
    write_holdout_diagnostics,
)
from hotel_booking.regression.models_v2.final_ensemble import (
    V2FinalEnsemble,
    build_v2_ensemble,
)
from hotel_booking.regression.preprocessing_v2 import extract_v2_xy


def _make_v2_df(n_rows: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-07-01", periods=700, freq="D")
    chosen = rng.choice(dates, size=n_rows, replace=True)
    lead = rng.integers(0, 120, size=n_rows)
    room = rng.choice(["A", "D", "E"], size=n_rows)
    base = np.where(room == "A", 95.0, np.where(room == "D", 130.0, 165.0))
    adr = base + 0.1 * lead + rng.normal(0.0, 4.0, size=n_rows)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(chosen).strftime("%Y-%m-%d"),
            "LeadTime": lead,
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
            "ReservedRoomType": room,
            "Agent": rng.choice([0, 9, 14, 240], size=n_rows),
            "CustomerType": rng.choice(["Transient", "Transient-Party"], size=n_rows),
            "ADR": np.clip(adr, 50.0, 300.0).round(2),
        }
    )


def test_weighted_median_and_trimmed_mean_exact_math() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 3))
    y = 10.0 + X[:, 0]

    consts = [10.0, 20.0, 30.0, 40.0, 100.0]
    fitted_list = [
        (f"m{i}", DummyRegressor(strategy="constant", constant=c).fit(X, y))
        for i, c in enumerate(consts)
    ]

    med = MedianVotingRegressor.from_fitted(fitted_list, n_features_in=3)
    np.testing.assert_allclose(med.predict(X[:4]), np.full(4, 30.0))

    trim = TrimmedMeanVotingRegressor.from_fitted(fitted_list, n_features_in=3, trim_count=1)
    # Dropping 10.0 and 100.0 leaves [20.0, 30.0, 40.0] -> mean 30.0
    np.testing.assert_allclose(trim.predict(X[:4]), np.full(4, 30.0))

    wt = WeightedAverageRegressor(
        estimators=[(f"m{i}", Ridge(alpha=float(i + 1))) for i in range(3)],
        weights=[2.0, 1.0, 1.0],
    ).fit(X, y)
    np.testing.assert_allclose(wt.weights_, [0.5, 0.25, 0.25])
    assert wt.predict(X).shape == (20,)


@pytest.mark.parametrize(
    "strategy",
    ["equal", "weighted", "median", "trimmed_mean", "stacking", "l1_blend", "shrunk_l1_blend"],
)
def test_build_v2_ensemble_and_blenders(strategy: str) -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(90, 4))
    y = 100.0 + 4.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(0.0, 1.5, size=90)
    estimators = [
        ("ridge", Ridge(alpha=1.0)),
        ("huber", HuberRegressor()),
        ("hgbr", HistGradientBoostingRegressor(max_iter=25, min_samples_leaf=5, random_state=42)),
    ]
    ens = build_v2_ensemble(
        strategy=strategy,
        estimators=estimators,
        n_splits=3,
        min_oof_rows=20,
        seed=42,
    )
    fitted = clone(ens).fit(X[:75], y[:75])
    preds = fitted.predict(X[75:])
    assert preds.shape == (15,)
    assert np.isfinite(preds).all()

    if isinstance(fitted, (L1SimplexBlender, ShrunkL1SimplexBlender)):
        assert (fitted.weights_ >= -1e-9).all()
        assert float(np.sum(fitted.weights_)) == pytest.approx(1.0)
        if isinstance(fitted, ShrunkL1SimplexBlender):
            assert fitted.used_uniform_fallback_ is False

    assert isinstance(build_v2_ensemble("equal"), V2FinalEnsemble)


def test_oof_stacking_forward_chaining_and_shrunk_l1_uniform_fallback() -> None:
    df = _make_v2_df(n_rows=80, seed=17)
    X, y = extract_v2_xy(df)

    from hotel_booking.regression.preprocessing_v2 import build_v2_scaled_ohe_preprocessor

    bases = [
        (
            "ridge",
            Pipeline([("prep", build_v2_scaled_ohe_preprocessor()), ("m", Ridge(alpha=1.0))]),
        ),
        (
            "huber",
            Pipeline([("prep", build_v2_scaled_ohe_preprocessor()), ("m", HuberRegressor())]),
        ),
    ]
    stacker = OOFStackingRegressor(
        estimators=bases,
        cv_mode="forward_chaining",
        n_splits=3,
        min_train_checkout_days=0,
        seed=42,
    ).fit(X.iloc[:65], y.iloc[:65])
    preds = stacker.predict(X.iloc[65:])
    assert preds.shape == (15,)
    assert np.isfinite(preds).all()

    blender_fb = ShrunkL1SimplexBlender(
        estimators=bases,
        shrinkage=0.25,
        min_oof_rows=500,
        seed=42,
    ).fit(X.iloc[:65], y.iloc[:65])
    assert blender_fb.used_uniform_fallback_ is True
    np.testing.assert_allclose(blender_fb.weights_, [0.5, 0.5])


def test_promotion_diversity_pool_and_holdout_diagnostics(tmp_path: Path) -> None:
    promo = choose_promotion(tuned_score=14.5, default_score=14.8, baseline_score=15.0)
    assert promo["promote"] is True and promo["source"] == "tuned"
    no_promo = choose_promotion(tuned_score=15.1, default_score=14.8, baseline_score=15.0)
    assert no_promo["promote"] is False and no_promo["source"] == "default_params"

    assert ensemble_family_bucket("mlp_numpy") == "neural"
    assert ensemble_family_bucket("log_trend_xgb") == "detrended_log"

    scored = [
        {"model_key": "xgb_a", "cv_metrics": {"val_rmse_mean": 14.0}},
        {"model_key": "xgboost_b", "cv_metrics": {"val_rmse_mean": 14.05}},
        {"model_key": "huber", "cv_metrics": {"val_rmse_mean": 14.4}},
        {"model_key": "mlp_numpy", "cv_metrics": {"val_rmse_mean": 14.5}},
    ]
    pool = select_diverse_ensemble_pool(scored, k=3, margin=1.0)
    keys = [m["model_key"] for m in pool]
    assert keys[0] == "xgb_a"
    assert "huber" in keys and "mlp_numpy" in keys

    df = _make_v2_df(n_rows=60, seed=31)
    X, y = extract_v2_xy(df)
    from hotel_booking.regression.models_v2.dual_model_search import build_pipeline_from_registry

    pipe = build_pipeline_from_registry("huber", {}).fit(X.iloc[:45], y.iloc[:45])
    paths = write_holdout_diagnostics("huber", pipe, X.iloc[45:], y.iloc[45:], tmp_path)
    assert paths["csv"].exists()
    assert paths["markdown"].exists()
    diag_df = pd.read_csv(paths["csv"])
    assert {"adr_band", "ReservedRoomType", "MarketSegment", "arrival_month"}.issubset(
        set(diag_df["dimension"])
    )


def test_catboost_pipeline_safe_clone_inside_ensembles() -> None:
    df = _make_v2_df(n_rows=75, seed=55)
    X, y = extract_v2_xy(df)
    from hotel_booking.regression.models_v2.dual_model_search import build_pipeline_from_registry

    cb_pipe = build_pipeline_from_registry("catboost", {"iterations": 20, "depth": 4})
    huber_pipe = build_pipeline_from_registry("huber", {})
    blender = build_v2_ensemble(
        "shrunk_l1_blend",
        estimators=[("catboost", cb_pipe), ("huber", huber_pipe)],
        min_oof_rows=10,
        n_splits=2,
        seed=42,
    ).fit(X.iloc[:60], y.iloc[:60])
    preds = blender.predict(X.iloc[60:])
    assert preds.shape == (15,)
    assert np.isfinite(preds).all()
    assert float(np.sum(blender.weights_)) == pytest.approx(1.0)
