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


@dataclass
class RealDataSplits:
    """Train/validation/holdout matrices and aligned metadata preprocessed on train only."""

    X_train: np.ndarray
    meta_train: pd.DataFrame
    df_train: pd.DataFrame
    X_val: np.ndarray
    meta_val: pd.DataFrame
    df_val: pd.DataFrame
    X_predict: np.ndarray
    meta_predict: pd.DataFrame
    df_predict: pd.DataFrame
    X_all: np.ndarray
    meta_all: pd.DataFrame
    df_all: pd.DataFrame
    preprocessor: ColumnTransformer
    feature_groups: FeatureGroups


def _positive_flag(series: pd.Series) -> pd.Series:
    """Create a 0/1 indicator while preserving NaNs for train-fitted imputation."""
    if series.notna().all():
        return (series > 0).astype(int)
    return series.gt(0).astype(float).where(series.notna())


def engineer_features(df, *, use_adr=USE_ADR, adr_cap=None, children_fill=0.0):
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
    df["TotalGuests"] = df["Adults"] + df["Children"].fillna(children_fill) + df["Babies"]
    df["HasWeekend"] = _positive_flag(df["StaysInWeekendNights"])
    df["HasSpecialReq"] = _positive_flag(df["TotalOfSpecialRequests"])
    df["HasPreviousCancellation"] = _positive_flag(df["PreviousCancellations"])
    df["HasPreviousBookings"] = _positive_flag(df["PreviousBookingsNotCanceled"])

    if use_adr:
        if "ADR" not in df.columns:
            raise ValueError("Missing columns: ['ADR']")
        if adr_cap is not None:
            df["ADR_clipped"] = df["ADR"].clip(lower=0, upper=adr_cap)
        else:
            df["ADR_clipped"] = df["ADR"]  # clipped after the split

    return df


def load_phase1_data(path=DATA_PATH, *, use_adr=USE_ADR, use_log=USE_LOG, cat_mode=CAT_MODE):
    """Read Phase 1 CSV, split 70/20/10 first, then engineer features with train stats only."""
    raw_df = pd.read_csv(path)

    # Split BEFORE any imputation, clipping, or feature engineering so val/test never leak.
    raw_rest, raw_predict = train_test_split(raw_df, test_size=0.10, random_state=SEED)
    raw_train, raw_val = train_test_split(raw_rest, test_size=0.20 / 0.90, random_state=SEED)

    children_fill = (
        float(raw_train["Children"].median())
        if "Children" in raw_train.columns and raw_train["Children"].notna().any()
        else 0.0
    )
    adr_cap = (
        float(raw_train["ADR"].quantile(0.99))
        if use_adr and "ADR" in raw_train.columns and raw_train["ADR"].notna().any()
        else None
    )

    df_train = engineer_features(
        raw_train, use_adr=use_adr, adr_cap=adr_cap, children_fill=children_fill
    )
    df_val = engineer_features(
        raw_val, use_adr=use_adr, adr_cap=adr_cap, children_fill=children_fill
    )
    df_predict = engineer_features(
        raw_predict, use_adr=use_adr, adr_cap=adr_cap, children_fill=children_fill
    )
    df = pd.concat([df_train, df_val, df_predict]).loc[raw_df.index]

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

    missing_columns = [col for col in all_features if col not in df_train.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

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


def _build_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Build row-aligned metadata (BookingDate, IsCanceled, ADR, LeadTime)."""
    meta = df[[COL_CANCEL, COL_ADR, "LeadTime"]].copy()
    if COL_TIME in df:
        meta[COL_TIME] = df[COL_TIME]
    else:
        # Phase 1 stores arrival dates in date. Estimate booking dates from lead time.
        arrival_column = "date" if "date" in df else "ArrivalDate"
        meta[COL_TIME] = pd.to_datetime(df[arrival_column], errors="coerce") - pd.to_timedelta(
            df["LeadTime"], unit="D"
        )
    return meta.reset_index(drop=True)


def load_real_data_splits(
    path=DATA_PATH,
    *,
    use_adr=USE_ADR,
    use_log=USE_LOG,
    cat_mode=CAT_MODE,
) -> RealDataSplits:
    """Load Phase 1 splits and fit imputation/clipping/scaling strictly on 70% train."""
    df, (df_train, df_val, df_predict), feature_groups = load_phase1_data(
        path, use_adr=use_adr, use_log=use_log, cat_mode=cat_mode
    )
    features = feature_groups.all_features
    preprocessor = build_preprocessor(feature_groups)
    X_train = as_dense_float(preprocessor.fit_transform(df_train[features]))
    X_val = as_dense_float(preprocessor.transform(df_val[features]))
    X_predict = as_dense_float(preprocessor.transform(df_predict[features]))
    X_all = as_dense_float(preprocessor.transform(df[features]))

    return RealDataSplits(
        X_train=X_train,
        meta_train=_build_metadata(df_train),
        df_train=df_train.reset_index(drop=True),
        X_val=X_val,
        meta_val=_build_metadata(df_val),
        df_val=df_val.reset_index(drop=True),
        X_predict=X_predict,
        meta_predict=_build_metadata(df_predict),
        df_predict=df_predict.reset_index(drop=True),
        X_all=X_all,
        meta_all=_build_metadata(df),
        df_all=df.reset_index(drop=True),
        preprocessor=preprocessor,
        feature_groups=feature_groups,
    )


def load_real_data(path=DATA_PATH):
    """Return train-fitted encoded features and row-aligned metadata for full dataset."""
    splits = load_real_data_splits(path)
    return splits.X_all, splits.meta_all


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
