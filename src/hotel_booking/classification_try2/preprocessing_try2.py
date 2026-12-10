from pathlib import Path
import pandas as pd


# ==================== PATHS ====================

ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = ROOT / "data/processed/H2_cleaned.csv"

ADDITIONAL_FEATURES = [
    "ADR",
    "DepositType",
    "TotalOfSpecialRequests",
]

# Columns always dropped (known only after booking or directly equal to target)
LEAKAGE_COLUMNS = [
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "ADR",
    "DepositType",
]

# Original 22 features used by main_pipeline.py to keep the exact same train/test split
ORIGINAL_GROUP_COLUMNS = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "Agent",
    "CustomerType",
    "has_agent",
    "total_guests",
    "total_nights",
    "has_children",
    "is_prev_canceller",
    "arrival_days",
]


# ==================== PREPROCESSING (TRY 2) ====================

def MakeClassificationTry2(include_additional=True):
    """
    Load H2_cleaned.csv (read-only) and add only simple, high-impact booking-time features.
    Does NOT overwrite any existing CSV files.
    """
    # 1. Load cleaned dataset
    df = pd.read_csv(INPUT_PATH)
    df.columns = df.columns.str.strip()

    # 2. Remove leakage columns
    excluded = [
        col for col in LEAKAGE_COLUMNS
        if not (include_additional and col in ADDITIONAL_FEATURES)
    ]
    df = df.drop(columns=excluded)

    # 3. Handle missing values
    df["Children"] = df["Children"].fillna(0)
    df["Country"] = df["Country"].fillna("Unknown").astype(str)
    df["Agent"] = df["Agent"].fillna(0).astype(int)

    # 4. Original engineered features
    df["has_agent"] = (df["Agent"] != 0).astype(int)
    df["total_guests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["total_nights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["has_children"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    df["is_prev_canceller"] = (df["PreviousCancellations"] > 0).astype(int)

    arrival_date = pd.to_datetime(df["date"])
    df["arrival_days"] = (arrival_date - pd.Timestamp("2015-01-01")).dt.days

    # 5. NEW simple features (Try 2)
    # 5a. Timing features (seasonality + estimated booking date)
    df["arrival_month"] = arrival_date.dt.month
    df["arrival_dayofweek"] = arrival_date.dt.dayofweek
    df["booking_days"] = df["arrival_days"] - df["LeadTime"]

    # 5b. Simple domain ratios
    total_prev = df["PreviousCancellations"] + df["PreviousBookingsNotCanceled"]
    df["prev_cancel_ratio"] = df["PreviousCancellations"] / total_prev.clip(lower=1)

    if include_additional:
        df["adr_per_person"] = df["ADR"] / df["total_guests"].clip(lower=1)
        df["total_revenue"] = df["ADR"] * df["total_nights"].clip(lower=1)

    # 5c. Simple combined categories (e.g. which country books through which agent)
    agent_str = df["Agent"].astype(str)
    df["Agent"] = agent_str
    df["country_agent"] = df["Country"] + "_" + agent_str
    df["country_segment"] = df["Country"] + "_" + df["MarketSegment"].astype(str)
    df["agent_month"] = agent_str + "_" + df["arrival_month"].astype(str)
    df["room_month"] = df["ReservedRoomType"].astype(str) + "_" + df["arrival_month"].astype(str)

    df = df.drop(columns=["date"])
    return df
