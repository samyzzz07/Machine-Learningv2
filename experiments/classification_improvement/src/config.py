"""Configuration and constants for the isolated classification improvement experiments."""

from pathlib import Path

RANDOM_SEED = 42

# Repository root (read-only original data)
REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_H2_PATH = REPO_ROOT / "data" / "raw" / "H2.csv"
CLEANED_H2_PATH = REPO_ROOT / "data" / "processed" / "H2_cleaned.csv"
CLASSIFICATION_H2_PATH = REPO_ROOT / "data" / "processed" / "H2_classification.csv"

# Isolated experimental workspace
EXP_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = EXP_ROOT / "results"
MODELS_DIR = EXP_ROOT / "models"
LOGS_DIR = EXP_ROOT / "logs"

# Exact original feature definitions from src/hotel_booking/classification/
ORIG_NUMERICAL_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "total_guests",
    "total_nights",
    "arrival_days",
]

ORIG_CATEGORICAL_FEATURES = [
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "Agent",
    "CustomerType",
]

ORIG_BINARY_FEATURES = [
    "IsRepeatedGuest",
    "has_agent",
    "has_children",
    "is_prev_canceller",
]

ORIG_RF_FEATURES = [
    "Country",
    "Agent",
    "LeadTime",
    "CustomerType",
    "arrival_days",
    "MarketSegment",
    "Meal",
    "is_prev_canceller",
    "PreviousCancellations",
    "DistributionChannel",
    "PreviousBookingsNotCanceled",
    "IsRepeatedGuest",
    "ReservedRoomType",
]

ORIG_HGB_FEATURES = [
    "Agent",
    "Country",
    "LeadTime",
    "CustomerType",
    "arrival_days",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "MarketSegment",
    "total_nights",
    "DistributionChannel",
    "Meal",
    "IsRepeatedGuest",
    "ReservedRoomType",
]

# Post-booking / direct leakage columns strictly excluded from booking-creation models
DIRECT_AND_POST_BOOKING_LEAKAGE = [
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
]
