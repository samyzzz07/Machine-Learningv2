"""Domain feature engineering for booking-creation cancellation prediction (strictly leak-free)."""

import numpy as np
import pandas as pd


def build_feature_table(
    cleaned_df: pd.DataFrame,
    tier: str = "tier_a",
    include_deposit: bool = True,
    include_arrival_days: bool = True,
    include_engineered: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """
    Build a feature DataFrame from H2_cleaned + recovered Company without any post-booking leakage.

    Tiers:
      - 'tier_a': Strict booking-creation features (adds ADR, DepositType, Company, cyclical dates)
      - 'tier_b': Extended booking-time features (Tier A + TotalOfSpecialRequests)

    Returns:
      (X_df, num_cols, high_card_cat_cols, low_card_cat_cols)
    """
    df = cleaned_df.copy()
    dt = pd.to_datetime(df["date"])

    out = pd.DataFrame(index=df.index)

    # Core booking-creation numerical features
    out["LeadTime"] = df["LeadTime"].astype(float)
    out["StaysInWeekendNights"] = df["StaysInWeekendNights"].astype(float)
    out["StaysInWeekNights"] = df["StaysInWeekNights"].astype(float)
    out["Adults"] = df["Adults"].astype(float)
    out["Children"] = df["Children"].astype(float)
    out["Babies"] = df["Babies"].astype(float)
    out["PreviousCancellations"] = df["PreviousCancellations"].astype(float)
    out["PreviousBookingsNotCanceled"] = df["PreviousBookingsNotCanceled"].astype(float)
    out["IsRepeatedGuest"] = df["IsRepeatedGuest"].astype(float)
    out["ADR"] = df["ADR"].astype(float)

    if tier == "tier_b":
        out["TotalOfSpecialRequests"] = df["TotalOfSpecialRequests"].astype(float)

    if include_arrival_days:
        out["arrival_days"] = (dt - pd.Timestamp("2015-01-01")).dt.days.astype(float)

    if include_engineered:
        # Temporal seasonality (known at booking creation from requested arrival date & LeadTime)
        out["arrival_month"] = dt.dt.month.astype(float)
        out["arrival_week"] = dt.dt.isocalendar().week.astype(float)
        out["arrival_dayofweek"] = dt.dt.dayofweek.astype(float)
        out["arrival_dayofyear"] = dt.dt.dayofyear.astype(float)
        out["arrival_month_sin"] = np.sin(2 * np.pi * out["arrival_month"] / 12.0)
        out["arrival_month_cos"] = np.cos(2 * np.pi * out["arrival_month"] / 12.0)
        out["arrival_dow_sin"] = np.sin(2 * np.pi * out["arrival_dayofweek"] / 7.0)
        out["arrival_dow_cos"] = np.cos(2 * np.pi * out["arrival_dayofweek"] / 7.0)
        out["is_weekend_arrival"] = (dt.dt.dayofweek >= 4).astype(float)

        est_book_dt = dt - pd.to_timedelta(df["LeadTime"], unit="D")
        out["booking_month"] = est_book_dt.dt.month.astype(float)
        out["booking_month_sin"] = np.sin(2 * np.pi * out["booking_month"] / 12.0)
        out["booking_month_cos"] = np.cos(2 * np.pi * out["booking_month"] / 12.0)

        # Stay & guest ratios
        total_nights = out["StaysInWeekendNights"] + out["StaysInWeekNights"]
        total_guests = out["Adults"] + out["Children"] + out["Babies"]
        out["total_nights"] = total_nights
        out["weekend_night_ratio"] = out["StaysInWeekendNights"] / np.maximum(total_nights, 1.0)
        out["is_zero_nights"] = (total_nights == 0).astype(float)
        out["total_guests"] = total_guests
        out["has_children"] = ((out["Children"] + out["Babies"]) > 0).astype(float)
        out["has_babies"] = (out["Babies"] > 0).astype(float)
        out["adults_ratio"] = out["Adults"] / np.maximum(total_guests, 1.0)
        out["lead_time_per_night"] = out["LeadTime"] / (total_nights + 1.0)

        # Guest history ratios
        total_prev = out["PreviousCancellations"] + out["PreviousBookingsNotCanceled"]
        out["is_prev_canceller"] = (out["PreviousCancellations"] > 0).astype(float)
        out["total_prev_bookings"] = total_prev
        out["prev_cancel_ratio"] = out["PreviousCancellations"] / np.maximum(total_prev, 1.0)

        # Price / ADR features
        out["is_adr_zero"] = (out["ADR"] == 0).astype(float)
        out["adr_per_person"] = out["ADR"] / np.maximum(total_guests, 1.0)
        out["total_estimated_revenue"] = out["ADR"] * np.maximum(total_nights, 1.0)

        # Agency, corporate, and domestic indicators
        out["has_agent"] = (df["Agent"] != 0).astype(float)
        out["has_company"] = df["has_company"].astype(float)
        out["is_domestic_prt"] = (df["Country"] == "PRT").astype(float)
    else:
        out["has_agent"] = (df["Agent"] != 0).astype(float)
        out["has_company"] = df["has_company"].astype(float)
        out["total_guests"] = out["Adults"] + out["Children"] + out["Babies"]
        out["total_nights"] = out["StaysInWeekendNights"] + out["StaysInWeekNights"]
        out["has_children"] = ((out["Children"] + out["Babies"]) > 0).astype(float)
        out["is_prev_canceller"] = (out["PreviousCancellations"] > 0).astype(float)

    num_cols = list(out.columns)

    # High-cardinality categoricals
    out["Country"] = df["Country"].astype(str)
    out["Agent"] = df["Agent"].astype(str)
    out["Company"] = df["Company"].astype(str)
    high_card_cols = ["Country", "Agent", "Company"]

    if include_engineered:
        out["segment_channel"] = (
            df["MarketSegment"].astype(str) + "_" + df["DistributionChannel"].astype(str)
        )
        high_card_cols.append("segment_channel")

    # Low-cardinality categoricals
    low_card_cols = [
        "Meal",
        "MarketSegment",
        "DistributionChannel",
        "ReservedRoomType",
        "CustomerType",
    ]
    if include_deposit:
        low_card_cols.append("DepositType")

    for col in low_card_cols:
        out[col] = df[col].astype(str)

    return out, num_cols, high_card_cols, low_card_cols
