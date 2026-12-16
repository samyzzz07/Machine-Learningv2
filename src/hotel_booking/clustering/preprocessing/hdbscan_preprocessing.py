"""Dedicated continuous-density preprocessing pipeline for HDBSCAN clustering.

Designed to avoid the artificial dense regions caused by binary hyperplanes
(HasWeekend, HasSpecialReq) and repeated integer coordinates in Trial A:
  1. Replaces hard binary flags with smooth continuous behavioral ratios
     (WeekendRatio, RequestsPerNight) alongside LeadTime and TotalNights.
  2. Applies train-fitted p99 clipping + Yeo-Johnson power transform to numerics.
  3. Adds FAMD-weighted grouped categoricals (MarketSegment, Meal,
     ReservedRoomType, CustomerType with min_frequency=0.05, 0.5x block weight).
  4. Applies train-fitted PCA(3) to rotate axis-aligned discrete values into
     smooth continuous orthogonal axes, sharply reducing exact-duplicate spikes.

All transformations are strictly train-fitted with zero leakage (no ADR or IsCanceled).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

from hotel_booking.clustering.config import CLIP_UPPER_QUANTILE, SEED
from hotel_booking.clustering.preprocessing.data_loader import QuantileClipper

HDBSCAN_NUMERIC_FEATURES = [
    "LeadTime",
    "TotalNights",
    "WeekendRatio",
    "RequestsPerNight",
]

HDBSCAN_CATEGORICAL_FEATURES = [
    "MarketSegment",
    "Meal",
    "ReservedRoomType",
    "CustomerType",
]

HDBSCAN_ALL_FEATURES = HDBSCAN_NUMERIC_FEATURES + HDBSCAN_CATEGORICAL_FEATURES


class BlockScaler(BaseEstimator, TransformerMixin):
    """Multiply a standardized feature block by a fixed weight (FAMD-style balancing)."""

    def __init__(self, weight: float = 0.5):
        self.weight = weight

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) * float(self.weight)


def engineer_hdbscan_continuous_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build smooth continuous booking ratios row-wise without mutating input."""
    out = df.copy()
    required = [
        "LeadTime",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "TotalOfSpecialRequests",
        *HDBSCAN_CATEGORICAL_FEATURES,
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns for HDBSCAN pipeline: {missing}")

    if "TotalNights" not in out.columns:
        out["TotalNights"] = out["StaysInWeekendNights"] + out["StaysInWeekNights"]

    nights_denom = np.maximum(out["TotalNights"].to_numpy(dtype=float), 1.0)
    out["WeekendRatio"] = np.where(
        out["TotalNights"] > 0,
        out["StaysInWeekendNights"] / nights_denom,
        0.0,
    )
    out["RequestsPerNight"] = out["TotalOfSpecialRequests"] / nights_denom
    return out


def build_hdbscan_continuous_preprocessor(
    *,
    n_pca_components: int = 3,
    cat_weight: float = 0.5,
    min_cat_frequency: float = 0.05,
    clip_upper_quantile: float = CLIP_UPPER_QUANTILE,
    seed: int = SEED,
) -> Pipeline:
    """Build a train-fitted continuous-density preprocessor specifically for HDBSCAN."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clip", QuantileClipper(lower=0.0, upper_quantile=clip_upper_quantile)),
            ("power", PowerTransformer(method="yeo-johnson")),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    min_frequency=min_cat_frequency,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
            ("scaler", StandardScaler()),
            ("weight", BlockScaler(weight=cat_weight)),
        ]
    )

    column_block = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, HDBSCAN_NUMERIC_FEATURES),
            ("cat", categorical_pipe, HDBSCAN_CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("columns", column_block),
            ("pca", PCA(n_components=n_pca_components, random_state=seed)),
        ]
    )
