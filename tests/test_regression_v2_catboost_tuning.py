from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hotel_booking.regression.models_v2.catboost_tuning import tune_catboost_cv


def _make_synthetic_v2_csv(tmp_path: Path, n_rows: int = 80) -> Path:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2015-07-01", periods=790, freq="D")
    chosen = rng.choice(dates, size=n_rows, replace=True)
    df = pd.DataFrame(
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
    csv_path = tmp_path / "synthetic_v2_train.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_catboost_optuna_tuning_smoke(tmp_path: Path) -> None:
    train_csv = _make_synthetic_v2_csv(tmp_path, n_rows=80)
    out_json = tmp_path / "cb_tuned.json"

    report = tune_catboost_cv(
        train_path=train_csv,
        n_trials=2,
        search_splits=2,
        eval_splits=2,
        random_state=42,
        verify_second_seed=True,
        min_iterations=20,
        max_iterations=40,
        iteration_step=20,
        output_path=out_json,
    )

    assert out_json.exists()
    assert report["stage"] == "tuned_cv_only"
    assert report["cv_primary_seed42"]["cv_protocol"]["test_set_accessed"] is False
    assert report["cv_verification_seed999"]["cv_protocol"]["test_set_accessed"] is False
    assert report["optuna"]["n_trials_requested"] == 2
    assert report["best_params"]["allow_writing_files"] is False
    assert np.isfinite(report["cv_primary_seed42"]["metrics"]["val_rmse_mean"])
    assert np.isfinite(report["cv_verification_seed999"]["metrics"]["val_rmse_mean"])
