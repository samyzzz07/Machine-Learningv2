"""Connect load_real_data() to the Phase-1 preprocessing pipeline."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import SEED, COL_TIME, COL_CANCEL, COL_ADR

def load_demo(n=3000):
    rng = np.random.default_rng(SEED)
    group = rng.integers(0, 4, n)
    numeric = rng.normal(0, 2.5, (4, 6))[group] + rng.normal(0, 1, (n, 6))
    categorical = np.eye(4)[(group + rng.integers(0, 2, n)) % 4]
    X = StandardScaler().fit_transform(np.hstack([numeric, categorical]))
    lead = rng.integers(1, 180, n)
    arrival = pd.Timestamp("2015-07-01") + pd.to_timedelta(rng.integers(0, 790, n), unit="D")
    meta = pd.DataFrame({
        COL_TIME: arrival - pd.to_timedelta(lead, unit="D"),
        COL_CANCEL: (rng.random(n) < (0.12 + 0.10 * group)).astype(int),
        COL_ADR: 75 + 20 * group + rng.normal(0, 10, n),
        "LeadTime": lead
    })
    return X, meta

def load_real_data():
    # Replace this with your existing Phase-1 loader.
    # Return X (encoded/scaled numeric matrix) and aligned metadata DataFrame.
    # meta must contain BookingDate, IsCanceled, ADR, LeadTime.
    # Keep outcome columns out of X. If needed, approximate BookingDate using
    # ArrivalDate - LeadTime, and document that limitation.
    raise NotImplementedError("Connect this function to your Phase-1 pipeline.")

def validate_inputs(X, meta):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("X must be a finite 2D numeric matrix.")
    if len(X) != len(meta):
        raise ValueError("X and meta must have the same row count and row order.")
    required = [COL_TIME, COL_CANCEL, COL_ADR, "LeadTime"]
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")
    meta = meta.copy().reset_index(drop=True)
    meta[COL_TIME] = pd.to_datetime(meta[COL_TIME], errors="coerce")
    if meta[COL_TIME].isna().any():
        raise ValueError(f"{COL_TIME} has invalid or missing dates.")
    return X, meta
