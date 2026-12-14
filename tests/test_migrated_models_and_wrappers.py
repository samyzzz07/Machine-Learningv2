from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge

from hotel_booking.neural import MLP, MLPConfig, NumpyMLPRegressor
from hotel_booking.regression.models_v2.cv_utils import run_v2_cv
from hotel_booking.regression.models_v2.dual_model_search import (
    EXTENDED_MODEL_REGISTRY,
    MODEL_REGISTRY,
    build_pipeline_from_registry,
    get_model_registry,
    run_dual_model_search_cv,
)
from hotel_booking.regression.models_v2.wrappers import (
    ChronologicalEarlyStoppingXGB,
    DetrendedGBDTRegressor,
    DetrendedLGBMRegressor,
    DetrendedXGBRegressor,
    LogLGBMRegressor,
    LogTargetRegressor,
    LogTrendCatBoostRegressor,
    LogTrendDetrendedRegressor,
    LogTrendLGBMRegressor,
    LogTrendXGBRegressor,
    LogXGBRegressor,
    RecencyWeightedPipeline,
    TrendResidualRegressor,
    WinsorizedTargetRegressor,
)
from hotel_booking.regression.preprocessing_v2 import (
    SourceContractTabularPreprocessor,
    V2ScaledOHEPreprocessor,
    build_v2_scaled_ohe_preprocessor,
    extract_v2_xy,
)


def _make_v2_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-07-01", periods=700, freq="D")
    chosen = rng.choice(dates, size=n_rows, replace=True)
    lead = rng.integers(0, 120, size=n_rows)
    room = rng.choice(["A", "D", "E"], size=n_rows)
    base = np.where(room == "A", 90.0, np.where(room == "D", 125.0, 155.0))
    trend = (pd.to_datetime(chosen) - pd.Timestamp("2015-07-01")).days * 0.03
    adr = base + trend + 0.08 * lead + rng.normal(0.0, 6.0, size=n_rows)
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
            "ADR": np.clip(adr, 45.0, 320.0).round(2),
        }
    )


def test_model_registry_preserves_original_keys_and_exposes_extended() -> None:
    assert set(MODEL_REGISTRY.keys()) == {
        "xgboost",
        "lightgbm",
        "catboost",
        "hgbr",
        "random_forest",
    }
    base_only = get_model_registry(include_extended=False)
    assert set(base_only.keys()) == set(MODEL_REGISTRY.keys())

    merged = get_model_registry(include_extended=True)
    assert set(merged.keys()) == set(MODEL_REGISTRY.keys()) | set(EXTENDED_MODEL_REGISTRY.keys())
    for key, spec in merged.items():
        assert isinstance(spec.estimator_cls, type), f"{key} must store an uninstantiated class"
        assert spec.seed_trial["model"] == key


def test_scaled_ohe_and_source_contract_preprocessor() -> None:
    df = _make_v2_df(n_rows=80, seed=7)
    X, _y = extract_v2_xy(df)
    X_tr, X_val = X.iloc[:60].copy(), X.iloc[60:].copy()

    with pytest.raises(NotFittedError):
        build_v2_scaled_ohe_preprocessor().transform(X_val)

    prep = build_v2_scaled_ohe_preprocessor(min_frequency=5, clip_quantile=0.05).fit(X_tr)
    Z_tr = prep.transform(X_tr)
    Z_val = prep.transform(X_val)
    assert isinstance(prep, V2ScaledOHEPreprocessor)
    assert Z_tr.ndim == 2 and Z_val.shape[1] == Z_tr.shape[1]
    assert np.isfinite(Z_tr).all() and np.isfinite(Z_val).all()

    # Source contract supports extra booking-time columns while strictly rejecting DepositType
    X_source = X_tr.assign(Country="PRT", DistributionChannel="TA/TO")
    src_prep = SourceContractTabularPreprocessor(output_kind="scaled_ohe").fit(X_source)
    assert src_prep.transform(X_source).shape[0] == len(X_source)
    with pytest.raises(ValueError, match="DepositType"):
        SourceContractTabularPreprocessor().fit(X_source.assign(DepositType="No Deposit"))


@pytest.mark.parametrize(
    ("norm", "activation", "loss"),
    [
        ("none", "relu", "mse"),
        ("layer", "silu", "huber"),
        ("layer", "gelu", "mse"),
        ("batch", "tanh", "huber"),
    ],
)
def test_numpy_mlp_gradient_check_and_sklearn_wrapper(
    norm: str, activation: str, loss: str
) -> None:
    rng = np.random.default_rng(13)
    X = rng.normal(size=(24, 5))
    y = 2.0 * X[:, 0] - 0.5 * X[:, 1] + 0.1 * X[:, 2] ** 2

    cfg = MLPConfig(
        task="regression",
        hidden=(8, 4),
        activation=activation,
        norm=norm,
        dropout=0.0,
        loss=loss,
        dtype="float64",
        seed=42,
    )
    net = MLP(cfg).initialize(n_features=5, seed=42)
    pairs = net.numeric_gradient(X, y, training=(norm == "batch"), max_checks=4)
    for analytic, numerical in pairs:
        np.testing.assert_allclose(analytic, numerical, rtol=1e-4, atol=1e-5)

    reg = NumpyMLPRegressor(
        hidden=(16, 8),
        activation=activation,
        norm=norm if norm != "batch" else "layer",
        loss=loss,
        epochs=15,
        patience=5,
        batch_size=8,
        seed=42,
    )
    with pytest.raises(NotFittedError):
        reg.predict(X)
    reg_cloned = clone(reg).fit(sparse.csr_matrix(X), y)
    preds = reg_cloned.predict(sparse.csr_matrix(X))
    assert preds.shape == (24,)
    assert np.isfinite(preds).all()


@pytest.mark.parametrize(
    "model_key",
    ["lasso", "elastic_net", "linear_svr", "huber", "mlp_sklearn", "mlp_numpy", "trend_residual"],
)
def test_new_standalone_models_via_registry_and_cv(model_key: str) -> None:
    df = _make_v2_df(n_rows=75, seed=19)
    X, y = extract_v2_xy(df)

    res = run_v2_cv(
        lambda: build_pipeline_from_registry(model_key, {}, feature_contract="v2"),
        X,
        y,
        model_name=model_key,
        n_splits=2,
        random_state=42,
    )
    assert np.isfinite(res["metrics"]["val_rmse_mean"])
    assert res["cv_protocol"]["n_splits"] == 2


@pytest.mark.parametrize("calib_mode", ["duan", "l1_calib", "median"])
def test_target_wrappers_clone_and_predict(calib_mode: str) -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(50, 4))
    y = np.exp(4.3 + 0.25 * X[:, 0]) + rng.normal(0.0, 2.0, size=50)

    win = clone(WinsorizedTargetRegressor(Ridge(alpha=1.0), upper_quantile=0.95)).fit(X, y)
    assert np.isfinite(win.predict(X)).all()

    log_reg = clone(
        LogTargetRegressor(Ridge(alpha=1.0), y_clip_quantile=0.95, calib_mode=calib_mode)
    ).fit(X, y)
    preds = log_reg.predict(X)
    assert preds.shape == (50,)
    assert np.isfinite(preds).all()
    assert (preds >= 0.0).all()

    tr_res = clone(TrendResidualRegressor(max_iter=20, min_samples_leaf=5)).fit(X, y)
    assert np.isfinite(tr_res.predict(X)).all()


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        (LogXGBRegressor, {"n_estimators": 20}),
        (LogLGBMRegressor, {"n_estimators": 20, "min_child_samples": 5}),
        (
            DetrendedGBDTRegressor,
            {"gbdt_type": "hgbr", "gbdt_params": {"max_iter": 20, "min_samples_leaf": 5}},
        ),
        (
            DetrendedXGBRegressor,
            {"n_estimators": 20, "use_otb": True, "use_season_priors": True},
        ),
        (DetrendedLGBMRegressor, {"n_estimators": 20, "min_child_samples": 5}),
        (
            LogTrendDetrendedRegressor,
            {"gbdt_type": "hgbr", "gbdt_params": {"max_iter": 20, "min_samples_leaf": 5}},
        ),
        (
            LogTrendXGBRegressor,
            {"n_estimators": 20, "use_otb": True, "recency_half_life_days": 180.0},
        ),
        (LogTrendLGBMRegressor, {"n_estimators": 20, "min_child_samples": 5}),
        (LogTrendCatBoostRegressor, {"iterations": 20}),
        (ChronologicalEarlyStoppingXGB, {"n_estimators": 30, "early_stopping_rounds": 5}),
    ],
)
def test_wrapped_and_two_stage_models_fit_clone_predict(cls: type, kwargs: dict) -> None:
    df = _make_v2_df(n_rows=80, seed=29)
    X, y = extract_v2_xy(df)
    X_tr, X_te = X.iloc[:60].reset_index(drop=True), X.iloc[60:].reset_index(drop=True)
    y_tr = y.iloc[:60].reset_index(drop=True)

    est = clone(cls(**kwargs))
    if isinstance(est, (LogXGBRegressor, LogLGBMRegressor)):
        from hotel_booking.regression.preprocessing_v2 import (
            build_v2_native_categorical_preprocessor,
        )

        pipe = RecencyWeightedPipeline(
            [
                ("prep", build_v2_native_categorical_preprocessor()),
                ("model", est),
            ],
            recency_half_life_days=180.0,
        ).fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
    else:
        fitted = est.fit(X_tr, y_tr)
        preds = fitted.predict(X_te)

    assert preds.shape == (len(X_te),)
    assert np.isfinite(preds).all()
    assert (preds >= 0.0).all()


def test_extended_dual_model_search_cv_mae_and_leakage_audit(tmp_path) -> None:
    df = _make_v2_df(n_rows=90, seed=41)
    train_csv = tmp_path / "ext_train.csv"
    audit_dir = tmp_path / "audit"
    df.to_csv(train_csv, index=False)

    report = run_dual_model_search_cv(
        train_path=train_csv,
        model_keys=["huber", "mlp_numpy", "log_trend_xgb"],
        n_trials=3,
        search_splits=2,
        verify_splits=2,
        max_rel_gap=0.80,
        top_k=2,
        random_state=42,
        output_path=None,
        primary_metric="mae",
        leakage_mode="warn",
        leakage_report_dir=audit_dir,
    )
    assert report["protocol"]["primary_metric"] == "mae"
    assert report["search_summary"]["total_feasible_trials"] >= 1
    assert report["leakage_audit"]["overall_status"] in ("PASS", "WARN")
    assert (audit_dir / "leakage_report.json").exists()
