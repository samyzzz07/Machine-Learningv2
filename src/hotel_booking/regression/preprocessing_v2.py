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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

from hotel_booking.leakage.guards import (
    REGRESSION_LEAKAGE_COLUMNS,
    QuantileClipper,
    arrival_dates_from_features,
)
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
V2_TREND_FEATURES = ["ArrivalDaysSinceStart", "BookingDaysSinceStart"]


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
    """Create calendar and timeline features from arrival dates."""
    # Keep the project's existing week-number convention exactly.
    january_first = pd.to_datetime(
        dates.dt.year.astype(str) + "-01-01",
        format="%Y-%m-%d",
    )
    january_starts_on_sunday = january_first.dt.day_of_week == 6
    week_numbers = dates.dt.strftime("%U").astype(int)
    week_numbers = week_numbers + (~january_starts_on_sunday).astype(int)
    week_numbers = week_numbers.to_numpy(dtype=float)

    week_angles = 2.0 * np.pi * (week_numbers - 1.0) / float(WEEK_CYCLE_PERIOD)
    days_of_year = dates.dt.day_of_year.to_numpy(dtype=float)
    day_angles = 2.0 * np.pi * (days_of_year - 1.0) / DAY_OF_YEAR_PERIOD
    days_since_anchor = (dates - TIMELINE_ANCHOR).dt.days.to_numpy(dtype=float)

    features = {
        "ArrivalDateWeekNumber": week_numbers,
        "ArrivalDateDayOfMonth": dates.dt.day.to_numpy(dtype=float),
        "ArrivalWeekCos": np.cos(week_angles).astype(float),
        "ArrivalDaysSinceStart": days_since_anchor,
        "ArrivalDayOfYearSin": np.sin(day_angles).astype(float),
        "ArrivalDayOfYearCos": np.cos(day_angles).astype(float),
        "ArrivalDateMonth": dates.dt.month_name().astype("string").to_numpy(),
        "ArrivalDayOfWeek": dates.dt.day_name().astype("string").to_numpy(),
    }
    return pd.DataFrame(features, index=dates.index)


def add_booking_date_features(dates: pd.Series, lead_time: pd.Series) -> pd.DataFrame:
    """Create booking-date features from arrival date minus lead time."""
    rounded_lead_days = np.rint(lead_time.to_numpy(dtype=float))
    lead_time_delta = pd.to_timedelta(rounded_lead_days, unit="D")
    booking_dates = dates - lead_time_delta

    days_since_anchor = (booking_dates - TIMELINE_ANCHOR).dt.days
    booking_months = booking_dates.dt.month_name().astype("string")
    features = {
        "BookingDaysSinceStart": days_since_anchor.to_numpy(dtype=float),
        "BookingMonth": booking_months.to_numpy(),
    }
    return pd.DataFrame(features, index=dates.index)


def prepare_v2_base_frame(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean raw inputs and add arrival-date features without learning from the data."""
    validate_v2_inputs(X)
    kept_columns = V2_RAW_NUMERIC_COLUMNS + V2_RAW_CATEGORICAL_COLUMNS
    cleaned = X[kept_columns].copy()

    for column in V2_RAW_NUMERIC_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="raise")

    # Normalize Agent and IsRepeatedGuest as whole-number strings.
    agent_values = _whole_number_text(cleaned["Agent"])
    cleaned["Agent"] = agent_values.mask(agent_values == "0").fillna("No agent")

    repeated_guest_values = _whole_number_text(cleaned["IsRepeatedGuest"])
    cleaned["IsRepeatedGuest"] = repeated_guest_values.fillna("Unknown")

    # Clean the remaining text categories.
    for column in V2_RAW_CATEGORICAL_COLUMNS:
        if column in ("Agent", "IsRepeatedGuest"):
            continue

        values = cleaned[column].astype("string").str.strip()
        blank_values = values.str.upper().isin(["", "NULL"])
        values = values.mask(blank_values)
        cleaned[column] = values.fillna("Unknown")

    dates = _parse_dates(X)
    calendar_features = add_arrival_calendar_and_timeline(dates)
    result = pd.concat([cleaned, calendar_features], axis=1)
    return result, dates


def is_zero_adr_business_rule(X: pd.DataFrame) -> np.ndarray:
    """Mark complimentary and zero-night bookings that must predict ADR = 0."""
    market_segment = X["MarketSegment"].astype("string").str.strip().fillna("")
    weekend_nights = pd.to_numeric(X["StaysInWeekendNights"], errors="coerce")
    week_nights = pd.to_numeric(X["StaysInWeekNights"], errors="coerce")

    # Missing night counts do not trigger the rule; the imputer handles them later.
    both_counts_present = weekend_nights.notna() & week_nights.notna()
    total_nights = weekend_nights + week_nights
    zero_night_booking = both_counts_present & (total_nights <= 0.0)
    complimentary_booking = market_segment == "Complementary"

    zero_rule_mask = complimentary_booking | zero_night_booking
    return zero_rule_mask.to_numpy(dtype=bool)


def predict_adr_with_zero_rule(X: pd.DataFrame, fitted_model: Any) -> np.ndarray:
    """Predict ADR, forcing complimentary and zero-night bookings to exactly zero."""
    zero_mask = is_zero_adr_business_rule(X)
    paid_mask = ~zero_mask

    predictions = np.zeros(len(X), dtype=float)
    if paid_mask.any():
        paid_rows = X.loc[paid_mask]
        paid_predictions = np.asarray(fitted_model.predict(paid_rows), dtype=float)
        predictions[paid_mask] = np.clip(paid_predictions, 0.0, None)

    return predictions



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
        """Build the numeric and categorical tables used by each model."""
        raw_numeric = df[self.impute_numeric_cols_].to_numpy(dtype=float)
        imputed_values = self.imputer_.transform(raw_numeric)
        numeric_all = pd.DataFrame(
            imputed_values,
            columns=self.impute_numeric_cols_,
            index=df.index,
        )

        numeric_all["TotalNights"] = (
            numeric_all["StaysInWeekendNights"] + numeric_all["StaysInWeekNights"]
        )
        numeric_all["TotalGuests"] = (
            numeric_all["Adults"] + numeric_all["Children"] + numeric_all["Babies"]
        )

        booking_features = add_booking_date_features(dates, numeric_all["LeadTime"])
        numeric_all["BookingDaysSinceStart"] = booking_features[
            "BookingDaysSinceStart"
        ].to_numpy(dtype=float)

        # Children contributes to TotalGuests but is not itself a final feature.
        numeric_features = numeric_all[V2_NUMERIC_FEATURES].copy()
        categorical_without_booking_month = [
            column
            for column in V2_CATEGORICAL_FEATURES
            if column != "BookingMonth"
        ]
        categorical_features = pd.concat(
            [
                df[categorical_without_booking_month],
                booking_features[["BookingMonth"]],
            ],
            axis=1,
        )
        categorical_features = categorical_features[V2_CATEGORICAL_FEATURES]
        return numeric_features, categorical_features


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
        numeric_features, categorical_source = self._build_v2_tables(df, dates)

        categorical_data: dict[str, pd.Series] = {}
        for column in self.cat_features_:
            values = categorical_source[column].astype("string").fillna("Unknown")
            is_known = values.isin(self.categories_[column])
            values = values.where(is_known, pd.NA)
            categorical_data[column] = values.astype(self.cat_dtypes_[column])

        categorical_features = pd.DataFrame(categorical_data, index=df.index)
        _, _, ordered_features = get_v2_feature_names()
        combined_features = pd.concat([numeric_features, categorical_features], axis=1)
        return combined_features[ordered_features]



class V2CatBoostPreprocessor(_BaseV2TabularPreprocessor):
    """Fold-local V2 preprocessor outputting plain Python str categoricals for CatBoost."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> V2CatBoostPreprocessor:
        del y
        self._fit_numeric_and_booking(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "imputer_")
        df, dates = prepare_v2_base_frame(X)
        numeric_features, categorical_source = self._build_v2_tables(df, dates)

        categorical_data: dict[str, pd.Series] = {}
        for column in self.cat_features_:
            values = categorical_source[column].astype("string").fillna("Unknown")
            python_strings = [str(value) for value in values.to_list()]
            categorical_data[column] = pd.Series(
                python_strings,
                index=df.index,
                dtype=object,
            )
        categorical_features = pd.DataFrame(categorical_data, index=df.index)

        _, _, ordered_features = get_v2_feature_names()
        combined_features = pd.concat([numeric_features, categorical_features], axis=1)
        return combined_features[ordered_features]



class V2OHEPreprocessor(_BaseV2TabularPreprocessor):
    """Fold-local V2 preprocessor outputting a sparse OHE matrix for RF / OHE models."""

    def __init__(self, min_frequency: int | None = 10) -> None:
        self.min_frequency = min_frequency

    def fit(self, X: pd.DataFrame, y: Any = None) -> V2OHEPreprocessor:
        del y
        numeric_features, categorical_source = self._fit_numeric_and_booking(X)
        numeric_columns, categorical_columns, ordered_columns = get_v2_feature_names()

        # Agent is handled separately so rare agents can share an infrequent category.
        fold_columns = list(V2_FOLD_COLUMNS)
        other_categorical_columns = [
            column for column in categorical_columns if column not in fold_columns
        ]
        categorical_data: dict[str, pd.Series] = {}
        for column in categorical_columns:
            values = categorical_source[column].astype("string").fillna("Unknown")
            python_strings = [str(value) for value in values.to_list()]
            categorical_data[column] = pd.Series(
                python_strings,
                index=numeric_features.index,
                dtype=object,
            )
        categorical_features = pd.DataFrame(
            categorical_data,
            index=numeric_features.index,
        )
        full_features = pd.concat([numeric_features, categorical_features], axis=1)
        full_features = full_features[ordered_columns]

        self.encoder_ = ColumnTransformer(
            transformers=[
                ("num", "passthrough", numeric_columns),
                (
                    "cat_small",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                    other_categorical_columns,
                ),
                (
                    "cat_fold",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=self.min_frequency,
                        sparse_output=True,
                    ),
                    fold_columns,
                ),
            ]
        )
        self.encoder_.fit(full_features)
        return self


    def transform(self, X: pd.DataFrame) -> Any:
        check_is_fitted(self, ["imputer_", "encoder_"])
        df, dates = prepare_v2_base_frame(X)
        numeric_features, categorical_source = self._build_v2_tables(df, dates)

        _, categorical_columns, ordered_columns = get_v2_feature_names()
        categorical_data: dict[str, pd.Series] = {}
        for column in categorical_columns:
            values = categorical_source[column].astype("string").fillna("Unknown")
            python_strings = [str(value) for value in values.to_list()]
            categorical_data[column] = pd.Series(
                python_strings,
                index=df.index,
                dtype=object,
            )
        categorical_features = pd.DataFrame(categorical_data, index=df.index)
        full_features = pd.concat([numeric_features, categorical_features], axis=1)
        full_features = full_features[ordered_columns]
        return self.encoder_.transform(full_features)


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


class SourceContractTabularPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-local preprocessor supporting ``--feature-contract source`` frames.

    Accepts raw or cleaned booking-time H2 frames (dropping ``DepositType``
    and post-booking leakage columns) and emits ``native_cat``, ``catboost``,
    ``ohe``, or ``scaled_ohe`` representations cleanly inside CV folds.
    """

    def __init__(
        self,
        output_kind: str = "native_cat",
        min_frequency: int | None = 10,
        clip_quantile: float | None = None,
    ) -> None:
        self.output_kind = output_kind
        self.min_frequency = min_frequency
        self.clip_quantile = clip_quantile

    def _prepare_frame(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        forbidden = sorted(set(frame.columns) & set(REGRESSION_LEAKAGE_COLUMNS))
        if forbidden:
            raise ValueError(f"Leakage columns found in source-contract input: {forbidden}")

        arrival = arrival_dates_from_features(frame)
        if arrival is None:
            raise ValueError(
                "Source-contract input must include 'date' or ArrivalDateYear/Month/DayOfMonth."
            )

        out = frame.drop(
            columns=[
                c
                for c in (
                    "date",
                    "ArrivalDateYear",
                    "ArrivalDateMonth",
                    "ArrivalDateDayOfMonth",
                    "ArrivalDateWeekNumber",
                    "Company",
                )
                if c in frame.columns
            ]
        ).copy()

        raw_num_cols: list[str] = []
        raw_cat_cols: list[str] = []
        for col in out.columns:
            if col in ("Agent", "IsRepeatedGuest"):
                raw_cat_cols.append(col)
                continue
            if pd.api.types.is_numeric_dtype(out[col]):
                raw_num_cols.append(col)
                out[col] = pd.to_numeric(out[col], errors="coerce")
            else:
                raw_cat_cols.append(col)
                text = out[col].astype("string").str.strip()
                text = text.mask(text.str.upper().isin(["", "NULL"]))
                out[col] = text.fillna("Unknown")

        if "Agent" in out.columns:
            agent_raw = out["Agent"].astype("string").str.strip()
            agent_nums = pd.to_numeric(agent_raw, errors="coerce")
            formatted_agent = agent_nums.round().astype("Int64").astype("string")
            resolved_agent = agent_raw.where(agent_nums.isna(), formatted_agent)
            out["Agent"] = (
                resolved_agent.mask(resolved_agent.isin(["0", "", "NULL", "nan", "None"]))
                .fillna("No agent")
            )
        if "IsRepeatedGuest" in out.columns:
            rep_raw = out["IsRepeatedGuest"].astype("string").str.strip()
            rep_nums = pd.to_numeric(rep_raw, errors="coerce")
            formatted_rep = rep_nums.round().astype("Int64").astype("string")
            resolved_rep = rep_raw.where(rep_nums.isna(), formatted_rep)
            out["IsRepeatedGuest"] = (
                resolved_rep.mask(resolved_rep.isin(["", "NULL", "nan", "None"]))
                .fillna("Unknown")
            )

        cal = add_arrival_calendar_and_timeline(arrival)
        merged = pd.concat([out, cal], axis=1)
        return merged, pd.DataFrame(
            {"arrival": arrival, "lead": out.get("LeadTime", pd.Series(0.0, index=out.index))}
        )

    def fit(
        self, X: pd.DataFrame, y: Any = None
    ) -> SourceContractTabularPreprocessor:
        del y
        merged, meta = self._prepare_frame(X)
        cal_cats = ["ArrivalDateMonth", "ArrivalDayOfWeek"]
        raw_cats = [
            c
            for c in merged.columns
            if not pd.api.types.is_numeric_dtype(merged[c]) and c not in cal_cats
        ]
        self.raw_num_cols_ = [c for c in merged.columns if pd.api.types.is_numeric_dtype(merged[c])]
        self.cat_cols_ = cal_cats + raw_cats + ["BookingMonth"]

        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        imputed = self.imputer_.fit_transform(merged[self.raw_num_cols_].to_numpy(dtype=float))
        num_df, cat_df = self._build_tables(merged, meta, imputed)
        self.num_cols_ = list(num_df.columns)
        self.ordered_cols_ = self.num_cols_ + self.cat_cols_

        if self.output_kind == "native_cat":
            self.categories_: dict[str, list[str]] = {}
            self.cat_dtypes_: dict[str, pd.CategoricalDtype] = {}
            for col in self.cat_cols_:
                clean = cat_df[col].astype("string").fillna("Unknown")
                uniq = sorted(str(v) for v in clean.unique().tolist())
                self.categories_[col] = uniq
                self.cat_dtypes_[col] = pd.CategoricalDtype(categories=uniq, ordered=False)
        elif self.output_kind in ("ohe", "scaled_ohe"):
            trend_cols = [c for c in V2_TREND_FEATURES if c in self.num_cols_]
            other_nums = [c for c in self.num_cols_ if c not in trend_cols]
            sparse_out = self.output_kind == "ohe"
            if self.output_kind == "scaled_ohe":
                other_steps: list[tuple[str, Any]] = []
                if self.clip_quantile is not None:
                    other_steps.append(
                        (
                            "clip",
                            QuantileClipper(
                                lower=float(self.clip_quantile),
                                upper=1.0 - float(self.clip_quantile),
                            ),
                        )
                    )
                other_steps.append(("scaler", RobustScaler()))
                num_transformers: list[tuple[str, Any, list[str]]] = [
                    ("trend", StandardScaler(), trend_cols),
                    ("num", Pipeline(other_steps), other_nums),
                ]
            else:
                num_transformers = [("num", "passthrough", self.num_cols_)]

            cat_clean = self._object_cat_frame(cat_df)
            full_df = pd.concat([num_df, cat_clean], axis=1)[self.ordered_cols_]
            ohe_kwargs: dict[str, Any] = {
                "sparse_output": sparse_out,
                "handle_unknown": (
                    "infrequent_if_exist" if self.min_frequency is not None else "ignore"
                ),
            }
            if self.min_frequency is not None:
                ohe_kwargs["min_frequency"] = self.min_frequency
            self.encoder_ = ColumnTransformer(
                [
                    *num_transformers,
                    ("cat", OneHotEncoder(**ohe_kwargs), self.cat_cols_),
                ]
            )
            self.encoder_.fit(full_df)
        elif self.output_kind != "catboost":
            raise ValueError(f"Unsupported output_kind {self.output_kind!r}")
        return self

    def _build_tables(
        self,
        merged: pd.DataFrame,
        meta: pd.DataFrame,
        imputed: np.ndarray,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        num_all = pd.DataFrame(imputed, columns=self.raw_num_cols_, index=merged.index)
        weekend = num_all.get("StaysInWeekendNights", pd.Series(0.0, index=merged.index))
        week = num_all.get("StaysInWeekNights", pd.Series(0.0, index=merged.index))
        adults = num_all.get("Adults", pd.Series(0.0, index=merged.index))
        children = num_all.get("Children", pd.Series(0.0, index=merged.index))
        babies = num_all.get("Babies", pd.Series(0.0, index=merged.index))
        lead = num_all.get("LeadTime", pd.Series(0.0, index=merged.index))

        num_all["TotalNights"] = weekend + week
        num_all["TotalGuests"] = adults + children + babies
        booking = add_booking_date_features(meta["arrival"], lead)
        num_all["BookingDaysSinceStart"] = booking["BookingDaysSinceStart"].to_numpy(dtype=float)

        base_cats = [c for c in self.cat_cols_ if c != "BookingMonth"]
        cat_df = pd.concat([merged[base_cats], booking[["BookingMonth"]]], axis=1)[self.cat_cols_]
        return num_all, cat_df

    def _object_cat_frame(self, cat_df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                col: pd.Series(
                    [str(v) for v in cat_df[col].astype("string").fillna("Unknown").to_list()],
                    index=cat_df.index,
                    dtype=object,
                )
                for col in self.cat_cols_
            },
            index=cat_df.index,
        )

    def transform(self, X: pd.DataFrame) -> Any:
        check_is_fitted(self, ["imputer_", "ordered_cols_"])
        merged, meta = self._prepare_frame(X)
        imputed = self.imputer_.transform(merged[self.raw_num_cols_].to_numpy(dtype=float))
        num_df, cat_df = self._build_tables(merged, meta, imputed)
        if self.output_kind == "native_cat":
            cat_data: dict[str, pd.Series] = {}
            for col in self.cat_cols_:
                clean = cat_df[col].astype("string").fillna("Unknown")
                masked = clean.where(clean.isin(self.categories_[col]), pd.NA)
                cat_data[col] = masked.astype(self.cat_dtypes_[col])
            return pd.concat([num_df, pd.DataFrame(cat_data, index=merged.index)], axis=1)[
                self.ordered_cols_
            ]
        if self.output_kind == "catboost":
            cat_clean = self._object_cat_frame(cat_df)
            return pd.concat([num_df, cat_clean], axis=1)[self.ordered_cols_]
        cat_clean = self._object_cat_frame(cat_df)
        full_df = pd.concat([num_df, cat_clean], axis=1)[self.ordered_cols_]
        return self.encoder_.transform(full_df)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        del input_features
        check_is_fitted(self, "ordered_cols_")
        if hasattr(self, "encoder_"):
            return self.encoder_.get_feature_names_out()
        return np.asarray(self.ordered_cols_, dtype=object)


class V2ScaledOHEPreprocessor(_BaseV2TabularPreprocessor):
    """Fold-local scaled dense OHE preprocessor for linear / SVR / MLP models.

    Places ``ArrivalDaysSinceStart`` and ``BookingDaysSinceStart`` first via
    ``StandardScaler`` (preserving trend conditioning without IQR blow-up),
    scales remaining numeric features with ``RobustScaler`` (plus optional
    fold-local ``QuantileClipper``), and dense one-hot encodes categoricals.
    """

    def __init__(
        self,
        min_frequency: int | None = 10,
        clip_quantile: float | None = None,
    ) -> None:
        self.min_frequency = min_frequency
        self.clip_quantile = clip_quantile

    def fit(self, X: pd.DataFrame, y: Any = None) -> V2ScaledOHEPreprocessor:
        del y
        num_df, cat_source = self._fit_numeric_and_booking(X)
        num_cols, cat_cols, ordered = get_v2_feature_names()
        trend_cols = [c for c in V2_TREND_FEATURES if c in num_cols]
        other_nums = [c for c in num_cols if c not in trend_cols]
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

        other_num_steps: list[tuple[str, Any]] = []
        if self.clip_quantile is not None:
            q = float(self.clip_quantile)
            other_num_steps.append(("clip", QuantileClipper(lower=q, upper=1.0 - q)))
        other_num_steps.append(("scaler", RobustScaler()))

        fold_handle_unknown = (
            "infrequent_if_exist" if self.min_frequency is not None else "ignore"
        )
        fold_kwargs: dict[str, Any] = {
            "handle_unknown": fold_handle_unknown,
            "sparse_output": False,
        }
        if self.min_frequency is not None:
            fold_kwargs["min_frequency"] = self.min_frequency

        self.encoder_ = ColumnTransformer(
            [
                ("trend", StandardScaler(), trend_cols),
                ("num", Pipeline(other_num_steps), other_nums),
                (
                    "cat_small",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    other_cats,
                ),
                ("cat_fold", OneHotEncoder(**fold_kwargs), fold_cats),
            ],
            sparse_threshold=0.0,
        )
        self.encoder_.fit(full_df)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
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
        return np.asarray(self.encoder_.transform(full_df), dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        del input_features
        check_is_fitted(self, "encoder_")
        return self.encoder_.get_feature_names_out()


def build_v2_scaled_ohe_preprocessor(
    min_frequency: int | None = 10,
    clip_quantile: float | None = None,
) -> V2ScaledOHEPreprocessor:
    """Return an unfitted fold-local scaled dense OHE preprocessor for linear / SVR / MLP models."""
    return V2ScaledOHEPreprocessor(
        min_frequency=min_frequency,
        clip_quantile=clip_quantile,
    )


def build_preprocessor_for_contract(
    output_kind: str,
    *,
    feature_contract: str = "v2",
    min_frequency: int | None = 10,
    clip_quantile: float | None = None,
) -> Any:
    """Factory selecting strict V2 or source-contract preprocessor for *output_kind*."""
    if feature_contract == "v2":
        if output_kind == "native_cat":
            return build_v2_native_categorical_preprocessor()
        if output_kind == "catboost":
            return build_v2_catboost_preprocessor()
        if output_kind == "ohe":
            return build_v2_ohe_preprocessor(min_frequency=min_frequency)
        if output_kind == "scaled_ohe":
            return build_v2_scaled_ohe_preprocessor(
                min_frequency=min_frequency,
                clip_quantile=clip_quantile,
            )
        raise ValueError(f"Unknown output_kind {output_kind!r}")
    if feature_contract == "source":
        return SourceContractTabularPreprocessor(
            output_kind=output_kind,
            min_frequency=min_frequency,
            clip_quantile=clip_quantile,
        )
    raise ValueError(f"Unsupported feature_contract {feature_contract!r}")


__all__ = [
    "DAY_OF_YEAR_PERIOD",
    "TIMELINE_ANCHOR",
    "V2_CATEGORICAL_FEATURES",
    "V2_FOLD_COLUMNS",
    "V2_NUMERIC_FEATURES",
    "V2_REQUIRED_RAW_COLUMNS",
    "V2_TREND_FEATURES",
    "WEEK_CYCLE_PERIOD",
    "SourceContractTabularPreprocessor",
    "V2CatBoostPreprocessor",
    "V2NativeCategoricalPreprocessor",
    "V2OHEPreprocessor",
    "V2ScaledOHEPreprocessor",
    "add_arrival_calendar_and_timeline",
    "add_booking_date_features",
    "build_preprocessor_for_contract",
    "build_v2_catboost_preprocessor",
    "build_v2_native_categorical_preprocessor",
    "build_v2_ohe_preprocessor",
    "build_v2_scaled_ohe_preprocessor",
    "extract_v2_xy",
    "get_v2_feature_names",
    "is_zero_adr_business_rule",
    "predict_adr_with_zero_rule",
    "prepare_v2_base_frame",
    "validate_v2_inputs",
]
