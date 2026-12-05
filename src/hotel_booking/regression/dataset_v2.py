"""V2 regression dataset builder: clean, filter ADR > 0, collapse feature twins, then split.

Implements the 5-step leak-free dataset preparation pipeline from raw ``H2.csv``
without touching the locked V1 artifacts (``H2_cleaned.csv``, ``train_test_split_v1.json``,
or ``models/shared/preprocessing/regression.py``):

1. Clean raw H2 rows using the exact repository cleaning rules, WITHOUT deduplicating yet.
2. Drop ``ADR <= 0`` rows (complimentary/placeholder stays) before grouping so zero-ADR
   rows cannot drag down a group's average price. At inference time, a simple business rule
   routes complimentary / 0-night stays directly to ``0.0`` before calling the regression model.
3. Keep only the 15 retained booking-time input columns + ``ADR``, dropping all 8 forbidden
   post-booking columns AND the 3 LOFO-pruned unused columns (``Country``,
   ``DistributionChannel``, ``DepositType``) so no hidden twins remain after feature selection.
4. Group by all 15 booking-time columns and average ``ADR`` so identical feature twins
   collapse to 1 unique row with their mean ``ADR``.
5. Split 80/20 (``random_state=42``) AFTER collapsing, guaranteeing 0.00% feature-twin
   overlap between train and test on the exact 25 model features and allowing standard
   KFold CV with zero profile leakage.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from models.shared.data.data_cleaning import load_h2  # noqa: E402
from models.shared.preprocessing.regression import TARGET  # noqa: E402

RAW_H2_PATH = REPO_ROOT / "data" / "raw" / "H2.csv"
V2_DATA_DIR = REPO_ROOT / "data" / "processed" / "regression_v2"
V2_FULL_PATH = V2_DATA_DIR / "H2_regression_v2.csv"
V2_TRAIN_PATH = V2_DATA_DIR / "regression_v2_train.csv"
V2_TEST_PATH = V2_DATA_DIR / "regression_v2_test.csv"
V2_METADATA_PATH = V2_DATA_DIR / "regression_v2_metadata.json"

# Dropped unused raw booking-time columns (verified via 5-fold LOFO + GroupKFold).
V2_DROPPED_RAW_COLUMNS = [
    "Country",
    "DistributionChannel",
    "DepositType",
]

# Exact 15 raw booking-time columns kept before collapsing twins (Children is kept here
# because it is needed to compute TotalGuests = Adults + Children + Babies).
BOOKING_TIME_COLUMNS = [
    "date",
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "Meal",
    "MarketSegment",
    "IsRepeatedGuest",
    "ReservedRoomType",
    "Agent",
    "CustomerType",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_raw_without_dedup(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Step 1: Apply repository cleaning rules to raw H2 WITHOUT dropping duplicates."""
    df = raw_df.copy()
    n_raw = len(df)

    missing_children = int(df["Children"].isna().sum())
    df["Children"] = pd.to_numeric(df["Children"], errors="raise").fillna(0)

    month_to_number = {calendar.month_name[m].lower(): m for m in range(1, 13)}
    month_numbers = df["ArrivalDateMonth"].astype("string").str.strip().str.lower().map(
        month_to_number
    )
    arrival_dates = pd.to_datetime(
        pd.DataFrame(
            {
                "year": df["ArrivalDateYear"],
                "month": month_numbers,
                "day": df["ArrivalDateDayOfMonth"],
            },
            index=df.index,
        ),
        errors="coerce",
    )
    if arrival_dates.isna().any():
        raise ValueError(f"Found {int(arrival_dates.isna().sum())} invalid arrival dates.")

    date_pos = int(df.columns.get_loc("ArrivalDateYear"))
    df.insert(date_pos, "date", arrival_dates.dt.strftime("%Y-%m-%d"))

    columns_to_drop = [
        "Company",
        "ArrivalDateYear",
        "ArrivalDateMonth",
        "ArrivalDateDayOfMonth",
        "ArrivalDateWeekNumber",
    ]
    df = df.drop(columns=columns_to_drop)

    bad_rows = (
        df["ADR"].eq(5400).fillna(False)
        | df["Babies"].isin([9, 10]).fillna(False)
        | df["Adults"].eq(0).fillna(False)
    )
    n_bad_rows = int(bad_rows.sum())
    df = df.loc[~bad_rows].copy()

    # Standardize missing Agent -> 0 (matching data_cleaning.py; later mapped to "No agent").
    df["Agent"] = pd.to_numeric(df["Agent"], errors="coerce").fillna(0).astype(int)

    stats = {
        "n_raw": n_raw,
        "missing_children_filled_zero": missing_children,
        "n_impossible_or_outlier_rows_removed": n_bad_rows,
        "n_after_clean_no_dedup": len(df),
    }
    return df.reset_index(drop=True), stats


def build_v2_regression_dataset(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Steps 1-4: clean (no dedup), filter ADR > 0, drop forbidden/unused cols, collapse."""
    cleaned, stats = clean_raw_without_dedup(raw_df)

    # Step 2: Drop ADR <= 0 (complimentary/placeholder stays) before averaging groups.
    nonpositive_mask = pd.to_numeric(cleaned[TARGET], errors="raise") <= 0
    n_nonpositive_adr = int(nonpositive_mask.sum())
    paid = cleaned.loc[~nonpositive_mask].copy()

    # Step 3: Keep only the 15 retained booking-time inputs + ADR.
    selected = paid[BOOKING_TIME_COLUMNS + [TARGET]].copy()

    # Ensure clean string formatting on text categoricals so identical keys always match.
    for col in selected.columns:
        if pd.api.types.is_object_dtype(selected[col]) or pd.api.types.is_string_dtype(
            selected[col]
        ):
            selected[col] = selected[col].astype("string").str.strip()

    # Step 4: Group by all 15 booking-time features and average ADR.
    grouped = (
        selected.groupby(BOOKING_TIME_COLUMNS, dropna=False, sort=True)[TARGET]
        .agg(ADR="mean", _group_size="size", _n_unique_adr="nunique")
        .reset_index()
    )
    n_multi_adr_groups = int((grouped["_n_unique_adr"] > 1).sum())
    n_collapsed_rows = len(grouped)
    collapsed = grouped[BOOKING_TIME_COLUMNS + [TARGET]].copy()

    if int(collapsed.duplicated(subset=BOOKING_TIME_COLUMNS).sum()) != 0:
        raise RuntimeError("Collapsed V2 dataset still contains duplicate booking-time keys.")

    summary: dict[str, Any] = {
        **stats,
        "n_nonpositive_adr_removed": n_nonpositive_adr,
        "n_after_positive_adr": len(paid),
        "n_duplicate_rows_collapsed": len(paid) - n_collapsed_rows,
        "n_unique_profiles": n_collapsed_rows,
        "n_multi_adr_groups_averaged": n_multi_adr_groups,
        "dropped_unused_raw_columns": list(V2_DROPPED_RAW_COLUMNS),
        "booking_time_columns": list(BOOKING_TIME_COLUMNS),
        "adr_min": round(float(collapsed[TARGET].min()), 4),
        "adr_median": round(float(collapsed[TARGET].median()), 4),
        "adr_mean": round(float(collapsed[TARGET].mean()), 4),
        "adr_max": round(float(collapsed[TARGET].max()), 4),
    }
    return collapsed, summary


def count_overlapping_profiles(train_df: pd.DataFrame, test_df: pd.DataFrame) -> int:
    """Return number of test rows whose booking-time feature profile also appears in train."""
    train_keys = set(train_df[BOOKING_TIME_COLUMNS].itertuples(index=False, name=None))
    return sum(
        1
        for row in test_df[BOOKING_TIME_COLUMNS].itertuples(index=False, name=None)
        if row in train_keys
    )


def split_v2_train_test(
    collapsed_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 5: Split collapsed unique-profile dataset 80/20 with verified 0% twin overlap."""
    if int(collapsed_df.duplicated(subset=BOOKING_TIME_COLUMNS).sum()) != 0:
        raise ValueError(
            "Input must be collapsed to unique booking-time profiles before splitting."
        )

    train_df, test_df = train_test_split(
        collapsed_df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    overlap = count_overlapping_profiles(train_df, test_df)
    if overlap != 0:
        raise RuntimeError(f"Expected 0 overlapping profiles across train/test, got {overlap}.")
    return train_df, test_df


def build_and_save_v2_dataset(
    raw_path: Path = RAW_H2_PATH,
    output_dir: Path = V2_DATA_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Build V2 regression dataset + 80/20 split from raw H2.csv and write CSVs + metadata."""
    raw_df = load_h2(raw_path)
    collapsed_df, summary = build_v2_regression_dataset(raw_df)
    train_df, test_df = split_v2_train_test(
        collapsed_df,
        test_size=test_size,
        random_state=random_state,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / V2_FULL_PATH.name
    train_path = output_dir / V2_TRAIN_PATH.name
    test_path = output_dir / V2_TEST_PATH.name
    metadata_path = output_dir / V2_METADATA_PATH.name

    collapsed_df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    metadata: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_version": "regression_v2_collapsed_paid_25f",
        "source_raw_path": str(raw_path.relative_to(REPO_ROOT)),
        "source_raw_sha256": _sha256_file(raw_path),
        "split": {
            "test_size": test_size,
            "random_state": random_state,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "train_test_profile_overlap": 0,
        },
        "summary": summary,
        "files": {
            "full_csv": str(full_path.relative_to(REPO_ROOT)),
            "train_csv": str(train_path.relative_to(REPO_ROOT)),
            "test_csv": str(test_path.relative_to(REPO_ROOT)),
            "full_sha256": _sha256_file(full_path),
            "train_sha256": _sha256_file(train_path),
            "test_sha256": _sha256_file(test_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = build_and_save_v2_dataset()
    print(json.dumps(meta, indent=2))
