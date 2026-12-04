"""Load Phase 1 bookings and prepare features shared by clustering experiments."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hotel_booking.clustering.config import (
    CAT_MODE,
    CLIP_UPPER_QUANTILE,
    COL_ADR,
    COL_CANCEL,
    COL_TIME,
    DATA_PATH,
    MIN_CAT_FREQ,
    SEED,
    USE_ADR,
    USE_LOG,
)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to [lower, train upper_quantile] to prevent outlier distortion."""

    def __init__(self, lower: float = 0.0, upper_quantile: float = CLIP_UPPER_QUANTILE):
        self.lower = lower
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


@dataclass
class FeatureGroups:
    numeric_features: list[str]
    linear_features: list[str]
    log_features: list[str]
    categorical_features: list[str]

    @property
    def all_features(self):
        return self.numeric_features + self.categorical_features


def load_demo(n=3000):
    rng = np.random.default_rng(SEED)
    group = rng.integers(0, 4, n)
    numeric = rng.normal(0, 2.5, (4, 6))[group] + rng.normal(0, 1, (n, 6))
    categorical = np.eye(4)[(group + rng.integers(0, 2, n)) % 4]
    X = StandardScaler().fit_transform(np.hstack([numeric, categorical]))
    lead = rng.integers(1, 180, n)
    arrival = pd.Timestamp("2015-07-01") + pd.to_timedelta(rng.integers(0, 790, n), unit="D")
    meta = pd.DataFrame(
        {
            COL_TIME: arrival - pd.to_timedelta(lead, unit="D"),
            COL_CANCEL: (rng.random(n) < (0.12 + 0.10 * group)).astype(int),
            COL_ADR: 75 + 20 * group + rng.normal(0, 10, n),
            "LeadTime": lead,
        }
    )
    return X, meta


def engineer_features(df, *, use_adr=USE_ADR, adr_cap=None):
    """Build derived Phase 1 booking features without mutating the input DataFrame."""
    df = df.copy()
    raw_required = [
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
        "TotalOfSpecialRequests",
    ]
    missing_raw = [col for col in raw_required if col not in df.columns]
    if missing_raw:
        raise ValueError(f"Missing columns: {missing_raw}")

    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    df["HasWeekend"] = (df["StaysInWeekendNights"] > 0).astype(int)
    df["HasSpecialReq"] = (df["TotalOfSpecialRequests"] > 0).astype(int)
    df["HasPreviousCancellation"] = (df["PreviousCancellations"] > 0).astype(int)
    df["HasPreviousBookings"] = (df["PreviousBookingsNotCanceled"] > 0).astype(int)

    if use_adr:
        if "ADR" not in df.columns:
            raise ValueError("Missing columns: ['ADR']")
        if adr_cap is not None:
            df["ADR_clipped"] = df["ADR"].clip(lower=0, upper=adr_cap)
        else:
            df["ADR_clipped"] = df["ADR"]  # clipped after the split

    return df


def load_phase1_data(path=DATA_PATH, *, use_adr=USE_ADR, use_log=USE_LOG, cat_mode=CAT_MODE):
    """Read the Phase 1 CSV, build booking features, and make a 70/20/10 split."""
    df = engineer_features(pd.read_csv(path), use_adr=use_adr)

    # Trial A clean behavioral feature set
    numeric_features = ["LeadTime", "TotalNights", "HasWeekend", "HasSpecialReq"]

    if use_adr:
        numeric_features.append("ADR_clipped")

    # Skewed, non-negative features that get train-fitted p99 clipping + log1p before scaling
    log_candidates = ["LeadTime", "TotalNights", "ADR_clipped"]
    log_features = [c for c in numeric_features if use_log and c in log_candidates]
    linear_features = [c for c in numeric_features if c not in log_features]

    if cat_mode == "none":
        categorical_features = []
    elif cat_mode == "reduced":
        categorical_features = ["MarketSegment", "DepositType"]
    elif cat_mode == "all":
        categorical_features = ["Meal", "MarketSegment", "DepositType", "ReservedRoomType"]
    else:
        raise ValueError("cat_mode must be 'all', 'reduced' or 'none'")

    all_features = numeric_features + categorical_features

    missing_columns = [col for col in all_features if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    df_rest, df_predict = train_test_split(df, test_size=0.10, random_state=SEED)
    df_train, df_val = train_test_split(df_rest, test_size=0.20 / 0.90, random_state=SEED)
    if use_adr:
        adr_cap = df_train["ADR"].quantile(0.99)
        for part in (df, df_train, df_val, df_predict):
            part["ADR_clipped"] = part["ADR"].clip(lower=0, upper=adr_cap)

    feature_groups = FeatureGroups(
        numeric_features, linear_features, log_features, categorical_features
    )
    return df, (df_train, df_val, df_predict), feature_groups


def build_preprocessor(feature_groups):
    linear_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )

    log_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clip", QuantileClipper(lower=0.0, upper_quantile=CLIP_UPPER_QUANTILE)),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=MIN_CAT_FREQ)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num_linear", linear_pipeline, feature_groups.linear_features),
            ("num_log", log_pipeline, feature_groups.log_features),
            ("cat", categorical_pipeline, feature_groups.categorical_features),
        ]
    )


def as_dense_float(X: object) -> np.ndarray:
    """Convert dense array-like or sparse preprocessing output to a float array."""
    toarray = getattr(X, "toarray", None)
    return np.asarray(toarray() if callable(toarray) else X, dtype=float)


def load_real_data(path=DATA_PATH):
    """Return encoded features and row-aligned metadata for agglomerative clustering."""
    df, (df_train, _, _), feature_groups = load_phase1_data(path)
    preprocessor = build_preprocessor(feature_groups)
    preprocessor.fit(df_train)
    X = as_dense_float(preprocessor.transform(df))

    meta = df[[COL_CANCEL, COL_ADR, "LeadTime"]].copy()
    if COL_TIME in df:
        meta[COL_TIME] = df[COL_TIME]
    else:
        # Phase 1 stores arrival dates in date. Estimate booking dates from lead time.
        arrival_column = "date" if "date" in df else "ArrivalDate"
        meta[COL_TIME] = pd.to_datetime(df[arrival_column], errors="coerce") - pd.to_timedelta(
            df["LeadTime"], unit="D"
        )
    return X, meta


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
