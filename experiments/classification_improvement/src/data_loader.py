"""Read-only dataset loading and Company recovery (exact alignment with H2_cleaned.csv)."""

import calendar

import pandas as pd
from config import CLASSIFICATION_H2_PATH, CLEANED_H2_PATH, RAW_H2_PATH


def load_baseline_classification_df() -> pd.DataFrame:
    """Load the exact H2_classification.csv produced by the original pipeline (read-only)."""
    df = pd.read_csv(CLASSIFICATION_H2_PATH)
    df.columns = df.columns.str.strip()
    return df


def load_cleaned_with_company() -> pd.DataFrame:
    """
    Load H2_cleaned.csv (read-only) and recover the 'Company' column from raw H2.csv
    by reproducing the exact cleaning + deduplication row mask in memory.
    Verifies exact 1-to-1 row alignment with H2_cleaned.csv.
    """
    cleaned = pd.read_csv(CLEANED_H2_PATH)
    cleaned.columns = cleaned.columns.str.strip()

    raw = pd.read_csv(
        RAW_H2_PATH,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )
    for col in raw.columns:
        dtype = raw[col].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            vals = raw[col].astype("string").str.strip().replace("", pd.NA)
            null_tok = vals.str.upper().eq("NULL").fillna(False)
            if col == "Children":
                null_tok |= vals.str.upper().eq("NA").fillna(False)
            vals.loc[null_tok] = pd.NA
            raw[col] = vals

    numeric_cols = [
        "IsCanceled",
        "LeadTime",
        "ArrivalDateYear",
        "ArrivalDateWeekNumber",
        "ArrivalDateDayOfMonth",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "IsRepeatedGuest",
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
        "BookingChanges",
        "DaysInWaitingList",
        "ADR",
        "RequiredCarParkingSpaces",
        "TotalOfSpecialRequests",
    ]
    for col in numeric_cols:
        raw[col] = pd.to_numeric(raw[col], errors="raise")

    raw["Children"] = raw["Children"].fillna(0)
    raw.loc[raw["Country"].eq("CN").fillna(False), "Country"] = "CHN"

    month_map = {calendar.month_name[m].lower(): m for m in range(1, 13)}
    date_parts = pd.DataFrame(
        {
            "year": raw["ArrivalDateYear"],
            "month": raw["ArrivalDateMonth"].str.lower().map(month_map),
            "day": raw["ArrivalDateDayOfMonth"],
        },
        index=raw.index,
    )
    raw["date"] = pd.to_datetime(date_parts, errors="raise").dt.strftime("%Y-%m-%d")

    # Apply exact row removal rules from data_cleaning.py
    remove_mask = (
        raw["ADR"].eq(5400).fillna(False)
        | raw["Babies"].isin([9, 10]).fillna(False)
        | raw["Adults"].eq(0).fillna(False)
    )
    raw_filtered = raw.loc[~remove_mask].copy()

    # Deduplicate on the exact 27 columns of H2_cleaned.csv (excluding Company)
    dedup_cols = list(cleaned.columns)
    raw_filtered["Agent"] = raw_filtered["Agent"].fillna(0).astype(int)
    raw_filtered["Country"] = raw_filtered["Country"].fillna("Unknown")

    dedup_mask = ~raw_filtered.duplicated(subset=dedup_cols, keep="first")
    aligned = raw_filtered.loc[dedup_mask].reset_index(drop=True)

    assert len(aligned) == len(cleaned), f"Alignment mismatch: {len(aligned)} vs {len(cleaned)}"
    assert (aligned["IsCanceled"].values == cleaned["IsCanceled"].values).all(), (
        "Target alignment mismatch!"
    )
    assert (aligned["LeadTime"].values == cleaned["LeadTime"].values).all(), (
        "LeadTime alignment mismatch!"
    )

    # Attach Company (0 = no company, integer ID otherwise) and has_company
    company_id = pd.to_numeric(aligned["Company"], errors="coerce").fillna(0).astype(int)
    cleaned["Company"] = company_id
    cleaned["has_company"] = (company_id != 0).astype(int)
    return cleaned
