"""Self-contained V2 regression preprocessing: 25 selected features + zero-ADR inference rule.

Designed to pair directly with ``dataset_v2.py`` (which already drops all 8 forbidden
post-booking columns and the 3 unused booking-time columns ``Country``,
``DistributionChannel``, and ``DepositType`` BEFORE collapsing twins and splitting 80/20).

Input schema (15 booking-time columns):
    date, LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies,
    PreviousCancellations, PreviousBookingsNotCanceled, Meal, MarketSegment,
    IsRepeatedGuest, ReservedRoomType, Agent, CustomerType

Output schema (25 model features = 16 numeric + 9 categorical):
- ``Children`` is imputed inside each fold to compute ``TotalGuests``, then dropped.
- Adds continuous timeline + cyclic calendar features (``ArrivalDateWeekNumber``,
  ``ArrivalDateDayOfMonth``, ``ArrivalWeekCos``, ``ArrivalDaysSinceStart``,
  ``ArrivalDayOfYearSin``, ``ArrivalDayOfYearCos``, ``ArrivalDateMonth``,
  ``ArrivalDayOfWeek``) and booking-date features (``BookingDaysSinceStart``,
  ``BookingMonth``) derived from ``date - imputed LeadTime``.

Provides:
- ``extract_v2_xy(df)`` -> ``(X, y)`` validated inputs and ``ADR`` target.
- ``build_v2_native_categorical_preprocessor()`` -> pandas ``CategoricalDtype`` (unseen ->
  ``pd.NA``) for ``XGBRegressor(enable_categorical=True)`` and ``LGBMRegressor``.
- ``build_v2_catboost_preprocessor()`` -> plain Python ``str`` (``object`` dtype) for
  ``CatBoostRegressor``.
- ``build_v2_ohe_preprocessor(min_frequency=10)`` -> sparse OHE matrix for
  ``RandomForestRegressor`` and other OHE models.
- ``predict_adr_with_zero_rule(X, model)`` -> hybrid inference wrapper implementing the
  business rule: if complimentary stay or 0-night stay -> ``0.0``, else AI prediction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from models.shared.preprocessing.regression import FORBIDDEN, TARGET

TIMELINE_ANCHOR = pd.Timestamp("2015-07-01")
WEEK_CYCLE_PERIOD = 53
DAY_OF_YEAR_PERIOD = 365.25

V2_RAW_NUMERIC_COLUMNS = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]
V2_RAW_CATEGORICAL_COLUMNS = [
    "Meal",
    "MarketSegment",
    "IsRepeatedGuest",
    "ReservedRoomType",
    "Agent",
    "CustomerType",
]
V2_REQUIRED_RAW_COLUMNS = ["date"] + V2_RAW_NUMERIC_COLUMNS + V2_RAW_CATEGORICAL_COLUMNS

V2_NUMERIC_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "ArrivalWeekCos",
    "ArrivalDaysSinceStart",
    "ArrivalDayOfYearSin",
    "ArrivalDayOfYearCos",
    "TotalNights",
    "TotalGuests",
    "BookingDaysSinceStart",
]
V2_CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "IsRepeatedGuest",
    "ReservedRoomType",
    "Agent",
    "CustomerType",
    "ArrivalDayOfWeek",
    "BookingMonth",
]
V2_FOLD_COLUMNS = ["Agent"]


def get_v2_feature_names() -> tuple[list[str], list[str], list[str]]:
    """Return ``(numeric_features, categorical_features, all_25_features)``."""
    numeric = list(V2_NUMERIC_FEATURES)
    categorical = list(V2_CATEGORICAL_FEATURES)
    return numeric, categorical, numeric + categorical


def _whole_number_text(series: pd.Series) -> pd.Series:
    """Turn 9, 9.0, and '9' into the string '9'; missing stays missing."""
    nums = pd.to_numeric(series, errors="raise")
    if ((nums.dropna() % 1) != 0).any():
        raise ValueError(f"{series.name or 'column'} has non-whole numbers.")
    return nums.round().astype("Int64").astype("string")


def _parse_dates(X: pd.DataFrame) -> pd.Series:
    if "date" not in X.columns:
        raise ValueError("Missing required column 'date'.")
    if pd.api.types.is_datetime64_any_dtype(X["date"]):
        dates = X["date"]
    else:
        dates = pd.to_datetime(X["date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any():
        raise ValueError(f"'date' has {int(dates.isna().sum())} missing values.")
    return dates


def validate_v2_inputs(X: pd.DataFrame) -> None:
    """Ensure X contains the 15 required booking-time columns and zero leakage columns."""
    if X.columns.has_duplicates:
        dupes = sorted(X.columns[X.columns.duplicated()].unique())
        raise ValueError(f"Duplicate column names in X: {dupes}")
    present = set(X.columns)
    if TARGET in present:
        raise ValueError(f"The target {TARGET} must not be in X.")
    forbidden = sorted(present & set(FORBIDDEN))
    if forbidden:
        raise ValueError(f"Forbidden post-booking columns found in X: {forbidden}")
    missing = [c for c in V2_REQUIRED_RAW_COLUMNS if c not in present]
    if missing:
        raise ValueError(f"Missing required V2 input columns: {missing}")
    unexpected = sorted(present - set(V2_REQUIRED_RAW_COLUMNS))
    if unexpected:
        raise ValueError(f"Unapproved columns in X: {unexpected}")


def extract_v2_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return validated V2 input frame (15 booking-time columns) and ``ADR`` target."""
    if df.columns.has_duplicates:
        raise ValueError("Input DataFrame has duplicate column names.")
    if TARGET not in df.columns:
        raise ValueError(f"Missing target column '{TARGET}'.")
    X = df[V2_REQUIRED_RAW_COLUMNS].copy()
    validate_v2_inputs(X)
    _parse_dates(X)  # Fail fast on malformed or missing dates.
    y = pd.to_numeric(df[TARGET], errors="raise").rename(TARGET)
    if y.isna().any():
        raise ValueError(f"{TARGET} has {int(y.isna().sum())} missing values.")
    return X, y


def add_arrival_calendar_and_timeline(dates: pd.Series) -> pd.DataFrame:
    """Derive deterministic arrival calendar, cyclic, and continuous timeline features."""
    jan1 = pd.to_datetime(dates.dt.year.astype(str) + "-01-01", format="%Y-%m-%d")
    jan1_is_sunday = jan1.dt.day_of_week == 6
    week_num = (dates.dt.strftime("%U").astype(int) + (~jan1_is_sunday).astype(int)).to_numpy(
        dtype=float
    )
    week_theta = 2.0 * np.pi * (week_num - 1.0) / float(WEEK_CYCLE_PERIOD)

    doy = dates.dt.day_of_year.to_numpy(dtype=float)
    doy_theta = 2.0 * np.pi * (doy - 1.0) / DAY_OF_YEAR_PERIOD
    arrival_days = (dates - TIMELINE_ANCHOR).dt.days.to_numpy(dtype=float)

    return pd.DataFrame(
        {
            "ArrivalDateWeekNumber": week_num,
            "ArrivalDateDayOfMonth": dates.dt.day.to_numpy(dtype=float),
            "ArrivalWeekCos": np.cos(week_theta).astype(float),
            "ArrivalDaysSinceStart": arrival_days,
            "ArrivalDayOfYearSin": np.sin(doy_theta).astype(float),
            "ArrivalDayOfYearCos": np.cos(doy_theta).astype(float),
            "ArrivalDateMonth": dates.dt.month_name().astype("string").to_numpy(),
            "ArrivalDayOfWeek": dates.dt.day_name().astype("string").to_numpy(),
        },
        index=dates.index,
    )


def add_booking_date_features(dates: pd.Series, lead_time: pd.Series) -> pd.DataFrame:
    """Derive BookingDate = ArrivalDate - imputed LeadTime features kept in V2."""
    lead_days = pd.to_timedelta(np.rint(lead_time.to_numpy(dtype=float)), unit="D")
    booking_dates = dates - lead_days
    return pd.DataFrame(
        {
            "BookingDaysSinceStart": (booking_dates - TIMELINE_ANCHOR).dt.days.to_numpy(
                dtype=float
            ),
            "BookingMonth": booking_dates.dt.month_name().astype("string").to_numpy(),
        },
        index=dates.index,
    )


def prepare_v2_base_frame(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Stateless row-level cleaning + arrival calendar/timeline derivation (learns nothing)."""
    validate_v2_inputs(X)
    out = X[V2_RAW_NUMERIC_COLUMNS + V2_RAW_CATEGORICAL_COLUMNS].copy()

    for col in V2_RAW_NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="raise")

    agent = _whole_number_text(out["Agent"])
    out["Agent"] = agent.mask(agent == "0").fillna("No agent")
    out["IsRepeatedGuest"] = _whole_number_text(out["IsRepeatedGuest"]).fillna("Unknown")

    for col in V2_RAW_CATEGORICAL_COLUMNS:
        if col in ("Agent", "IsRepeatedGuest"):
            continue
        text = out[col].astype("string").str.strip()
        text = text.mask(text.str.upper().isin(["", "NULL"]))
        out[col] = text.fillna("Unknown")

    dates = _parse_dates(X)
    cal = add_arrival_calendar_and_timeline(dates)
    return pd.concat([out, cal], axis=1), dates


def is_zero_adr_business_rule(X: pd.DataFrame) -> np.ndarray:
    """Return True for stays routed to ADR = 0.0 by business rule before calling the model.

    Rules:
    - ``MarketSegment == "Complementary"`` (complimentary stays are not paid market rates).
    - ``StaysInWeekendNights + StaysInWeekNights == 0`` (0-night stays are 100% ADR == 0),
      only triggered when both night counts are non-missing so missing values reach the imputer.
    """
    segment = X["MarketSegment"].astype("string").str.strip().fillna("")
    weekend = pd.to_numeric(X["StaysInWeekendNights"], errors="coerce")
    week = pd.to_numeric(X["StaysInWeekNights"], errors="coerce")
    zero_nights = weekend.notna() & week.notna() & ((weekend + week) <= 0.0)
    return ((segment == "Complementary") | zero_nights).to_numpy(dtype=bool)


def predict_adr_with_zero_rule(X: pd.DataFrame, fitted_model: Any) -> np.ndarray:
    """Hybrid inference: if complimentary or 0-night stay -> 0.0, else AI model prediction."""
    zero_mask = is_zero_adr_business_rule(X)
    preds = np.zeros(len(X), dtype=float)
    paid_mask = ~zero_mask
    if paid_mask.any():
        raw_preds = np.asarray(fitted_model.predict(X.loc[paid_mask]), dtype=float)
        preds[paid_mask] = np.clip(raw_preds, 0.0, None)
    return preds


class _BaseV2TabularPreprocessor(BaseEstimator, TransformerMixin):
    """Shared fold-local numeric median imputation, derived totals, and BookingDate math."""

    _IMPUTE_NUMERIC_COLS = V2_RAW_NUMERIC_COLUMNS + [
        "ArrivalDateWeekNumber",
        "ArrivalDateDayOfMonth",
        "ArrivalWeekCos",
        "ArrivalDaysSinceStart",
        "ArrivalDayOfYearSin",
        "ArrivalDayOfYearCos",
    ]

    def _fit_numeric_and_booking(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        df, dates = prepare_v2_base_frame(X)
        self.impute_numeric_cols_ = list(self._IMPUTE_NUMERIC_COLS)
        self.cat_features_ = list(V2_CATEGORICAL_FEATURES)
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.imputer_.fit(df[self.impute_numeric_cols_].to_numpy(dtype=float))
        return self._build_v2_tables(df, dates)

    def _build_v2_tables(
        self, df: pd.DataFrame, dates: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        imputed = self.imputer_.transform(df[self.impute_numeric_cols_].to_numpy(dtype=float))
        num_all = pd.DataFrame(imputed, columns=self.impute_numeric_cols_, index=df.index)
        num_all["TotalNights"] = num_all["StaysInWeekendNights"] + num_all["StaysInWeekNights"]
        num_all["TotalGuests"] = num_all["Adults"] + num_all["Children"] + num_all["Babies"]

        booking = add_booking_date_features(dates, num_all["LeadTime"])
        num_all["BookingDaysSinceStart"] = booking["BookingDaysSinceStart"].to_numpy(dtype=float)

        # Select only the 16 kept numeric features (dropping raw Children after TotalGuests).
        num_df = num_all[V2_NUMERIC_FEATURES].copy()
        base_cats = [c for c in V2_CATEGORICAL_FEATURES if c != "BookingMonth"]
        cat_source = pd.concat([df[base_cats], booking[["BookingMonth"]]], axis=1)[
            V2_CATEGORICAL_FEATURES
        ]
        return num_df, cat_source

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        del input_features
        _, _, ordered = get_v2_feature_names()
        return np.asarray(ordered, dtype=object)


class V2NativeCategoricalPreprocessor(_BaseV2TabularPreprocessor):
    """Fold-local V2 preprocessor outputting pandas CategoricalDtype for XGBoost / LightGBM."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> V2NativeCategoricalPreprocessor:
        del y
        _, cat_source = self._fit_numeric_and_booking(X)
        self.categories_: dict[str, list[str]] = {}
        self.cat_dtypes_: dict[str, pd.CategoricalDtype] = {}
        for col in self.cat_features_:
            clean = cat_source[col].astype("string").fillna("Unknown")
            uniq = sorted(str(v) for v in clean.unique().tolist())
            self.categories_[col] = uniq
            self.cat_dtypes_[col] = pd.CategoricalDtype(categories=uniq, ordered=False)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["imputer_", "categories_", "cat_dtypes_"])
        df, dates = prepare_v2_base_frame(X)
        num_df, cat_source = self._build_v2_tables(df, dates)

        cat_data: dict[str, pd.Series] = {}
        for col in self.cat_features_:
            clean = cat_source[col].astype("string").fillna("Unknown")
            masked = clean.where(clean.isin(self.categories_[col]), pd.NA)
            cat_data[col] = masked.astype(self.cat_dtypes_[col])
        cat_df = pd.DataFrame(cat_data, index=df.index)

        _, _, ordered = get_v2_feature_names()
        return pd.concat([num_df, cat_df], axis=1)[ordered]


class V2CatBoostPreprocessor(_BaseV2TabularPreprocessor):
    """Fold-local V2 preprocessor outputting plain Python str categoricals for CatBoost."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> V2CatBoostPreprocessor:
        del y
        self._fit_numeric_and_booking(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "imputer_")
        df, dates = prepare_v2_base_frame(X)
        num_df, cat_source = self._build_v2_tables(df, dates)

        cat_data = {
            col: pd.Series(
                [str(v) for v in cat_source[col].astype("string").fillna("Unknown").to_list()],
                index=df.index,
                dtype=object,
            )
            for col in self.cat_features_
        }
        cat_df = pd.DataFrame(cat_data, index=df.index)

        _, _, ordered = get_v2_feature_names()
        return pd.concat([num_df, cat_df], axis=1)[ordered]


class V2OHEPreprocessor(_BaseV2TabularPreprocessor):
    """Fold-local V2 preprocessor outputting a sparse OHE matrix for RF / OHE models."""

    def __init__(self, min_frequency: int | None = 10) -> None:
        self.min_frequency = min_frequency

    def fit(self, X: pd.DataFrame, y: Any = None) -> V2OHEPreprocessor:
        del y
        num_df, cat_source = self._fit_numeric_and_booking(X)
        num_cols, cat_cols, ordered = get_v2_feature_names()
        fold_cats = list(V2_FOLD_COLUMNS)
        other_cats = [c for c in cat_cols if c not in fold_cats]

        cat_clean = pd.DataFrame(
            {
                col: pd.Series(
                    [str(v) for v in cat_source[col].astype("string").fillna("Unknown").to_list()],
                    index=num_df.index,
                    dtype=object,
                )
                for col in cat_cols
            },
            index=num_df.index,
        )
        full_df = pd.concat([num_df, cat_clean], axis=1)[ordered]

        self.encoder_ = ColumnTransformer(
            [
                ("num", "passthrough", num_cols),
                (
                    "cat_small",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                    other_cats,
                ),
                (
                    "cat_fold",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=self.min_frequency,
                        sparse_output=True,
                    ),
                    fold_cats,
                ),
            ]
        )
        self.encoder_.fit(full_df)
        return self

    def transform(self, X: pd.DataFrame) -> Any:
        check_is_fitted(self, ["imputer_", "encoder_"])
        df, dates = prepare_v2_base_frame(X)
        num_df, cat_source = self._build_v2_tables(df, dates)
        _, cat_cols, ordered = get_v2_feature_names()

        cat_clean = pd.DataFrame(
            {
                col: pd.Series(
                    [str(v) for v in cat_source[col].astype("string").fillna("Unknown").to_list()],
                    index=df.index,
                    dtype=object,
                )
                for col in cat_cols
            },
            index=df.index,
        )
        full_df = pd.concat([num_df, cat_clean], axis=1)[ordered]
        return self.encoder_.transform(full_df)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        del input_features
        check_is_fitted(self, "encoder_")
        return self.encoder_.get_feature_names_out()


def build_v2_native_categorical_preprocessor() -> V2NativeCategoricalPreprocessor:
    """Return an unfitted fold-local V2 preprocessor for XGBoost (Native Cat) / LightGBM."""
    return V2NativeCategoricalPreprocessor()


def build_v2_catboost_preprocessor() -> V2CatBoostPreprocessor:
    """Return an unfitted fold-local V2 preprocessor for CatBoost."""
    return V2CatBoostPreprocessor()


def build_v2_ohe_preprocessor(min_frequency: int | None = 10) -> V2OHEPreprocessor:
    """Return an unfitted fold-local sparse OHE V2 preprocessor for RF / OHE models."""
    return V2OHEPreprocessor(min_frequency=min_frequency)


__all__ = [
    "DAY_OF_YEAR_PERIOD",
    "TIMELINE_ANCHOR",
    "V2_CATEGORICAL_FEATURES",
    "V2_FOLD_COLUMNS",
    "V2_NUMERIC_FEATURES",
    "V2_REQUIRED_RAW_COLUMNS",
    "WEEK_CYCLE_PERIOD",
    "V2CatBoostPreprocessor",
    "V2NativeCategoricalPreprocessor",
    "V2OHEPreprocessor",
    "add_arrival_calendar_and_timeline",
    "add_booking_date_features",
    "build_v2_catboost_preprocessor",
    "build_v2_native_categorical_preprocessor",
    "build_v2_ohe_preprocessor",
    "extract_v2_xy",
    "get_v2_feature_names",
    "is_zero_adr_business_rule",
    "predict_adr_with_zero_rule",
    "prepare_v2_base_frame",
    "validate_v2_inputs",
]
