"""V2 regression dataset builder: filter ADR > 0, apply 3.0x IQR, collapse twins, then split.

Implements the leak-free dataset preparation pipeline starting from the team's cleaned
``data/processed/H2_cleaned.csv`` (read-only; NEVER modified) without touching any locked
V1 artifacts (``train_test_split_v1.json`` or ``models/shared/preprocessing/regression.py``):

1. Load ``H2_cleaned.csv`` (or clean raw ``H2.csv`` if a raw DataFrame is passed directly)
   and standardize ``Agent`` missing values to ``0``.
2. Drop ``ADR <= 0`` rows (complimentary/placeholder stays) before outlier filtering and
   grouping. At inference time, a simple business rule routes complimentary / 0-night stays
   directly to ``0.0`` before calling the regression model.
3. Apply Tukey's extreme-outlier ``3.0 * IQR`` fence on paid ``ADR`` (on ``H2_cleaned.csv``:
   ``Q1 = 85.03``, ``Q3 = 135.00``, ``IQR = 49.97``, keeping ``ADR <= 284.91``, dropping only
   ``94`` extreme tail rows = ``0.18%``) so extreme single-row billing anomalies like
   ``ADR = 510`` cannot skew squared-error folds or splits.
4. Keep only the 15 retained booking-time input columns + ``ADR``, dropping all 8 forbidden
   post-booking columns AND the 3 LOFO-pruned unused columns (``Country``,
   ``DistributionChannel``, ``DepositType``), then group by all 15 booking-time columns and
   average ``ADR`` so identical feature twins collapse to 1 unique row with their mean ``ADR``.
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

from hotel_booking.leakage.audit import compute_split_audit, run_leakage_checks
from hotel_booking.leakage.guards import (
    VALID_FEATURE_CONTRACTS,
    VALID_GROUPING_MODES,
    select_features_for_contract,
    split_source_chronological,
)
from hotel_booking.leakage.report import write_leakage_report, write_split_audit_reports

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from models.shared.data.data_cleaning import load_h2  # noqa: E402
from models.shared.preprocessing.regression import TARGET  # noqa: E402

RAW_H2_PATH = REPO_ROOT / "data" / "raw" / "H2.csv"
CLEANED_H2_PATH = REPO_ROOT / "data" / "processed" / "H2_cleaned.csv"
V1_SPLIT_PATH = REPO_ROOT / "outputs" / "results" / "regression" / "train_test_split_v1.json"
V2_DATA_DIR = REPO_ROOT / "data" / "processed" / "regression_v2"
V2_FULL_PATH = V2_DATA_DIR / "H2_regression_v2.csv"
V2_TRAIN_PATH = V2_DATA_DIR / "regression_v2_train.csv"
V2_TEST_PATH = V2_DATA_DIR / "regression_v2_test.csv"
V2_METADATA_PATH = V2_DATA_DIR / "regression_v2_metadata.json"

DEFAULT_IQR_MULTIPLIER = 3.0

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
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(65_536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def clean_raw_without_dedup(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the repository's cleaning rules to raw H2 without deduplicating rows."""
    df = raw_df.copy()
    n_raw = len(df)

    missing_children = int(df["Children"].isna().sum())
    children = pd.to_numeric(df["Children"], errors="raise")
    df["Children"] = children.fillna(0)

    month_to_number = {
        calendar.month_name[month].lower(): month
        for month in range(1, 13)
    }
    month_names = df["ArrivalDateMonth"].astype("string")
    month_names = month_names.str.strip().str.lower()
    month_numbers = month_names.map(month_to_number)

    date_parts = pd.DataFrame(
        {
            "year": df["ArrivalDateYear"],
            "month": month_numbers,
            "day": df["ArrivalDateDayOfMonth"],
        },
        index=df.index,
    )
    arrival_dates = pd.to_datetime(date_parts, errors="coerce")
    invalid_dates = int(arrival_dates.isna().sum())
    if invalid_dates:
        raise ValueError(f"Found {invalid_dates} invalid arrival dates.")

    # Insert the combined date where ArrivalDateYear used to appear.
    date_position = int(df.columns.get_loc("ArrivalDateYear"))
    date_strings = arrival_dates.dt.strftime("%Y-%m-%d")
    df.insert(date_position, "date", date_strings)

    columns_to_drop = [
        "Company",
        "ArrivalDateYear",
        "ArrivalDateMonth",
        "ArrivalDateDayOfMonth",
        "ArrivalDateWeekNumber",
    ]
    df = df.drop(columns=columns_to_drop)

    # Remove the same impossible or extreme rows as the original cleaning pipeline.
    bad_adr = df["ADR"].eq(5400).fillna(False)
    bad_babies = df["Babies"].isin([9, 10]).fillna(False)
    no_adults = df["Adults"].eq(0).fillna(False)
    bad_rows = bad_adr | bad_babies | no_adults
    n_bad_rows = int(bad_rows.sum())
    df = df.loc[~bad_rows].copy()

    # Match the repository convention: missing Agent values become zero.
    agent_values = pd.to_numeric(df["Agent"], errors="coerce")
    df["Agent"] = agent_values.fillna(0).astype(int)

    stats = {
        "n_raw": n_raw,
        "missing_children_filled_zero": missing_children,
        "n_impossible_or_outlier_rows_removed": n_bad_rows,
        "n_after_clean_no_dedup": len(df),
    }
    return df.reset_index(drop=True), stats


def _prepare_cleaned_input(input_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Accept either already-cleaned H2_cleaned (with ``date``) or raw H2.csv."""
    if "date" in input_df.columns and "ArrivalDateYear" not in input_df.columns:
        df = input_df.copy()
        missing_children = int(df["Children"].isna().sum())
        df["Children"] = pd.to_numeric(df["Children"], errors="raise").fillna(0)
        df["Agent"] = pd.to_numeric(df["Agent"], errors="coerce").fillna(0).astype(int)
        stats = {
            "n_raw": len(df),
            "missing_children_filled_zero": missing_children,
            "n_impossible_or_outlier_rows_removed": 0,
            "n_after_clean_no_dedup": len(df),
        }
        return df.reset_index(drop=True), stats
    return clean_raw_without_dedup(input_df)


def build_v2_regression_dataset(
    input_df: pd.DataFrame,
    *,
    iqr_multiplier: float | None = DEFAULT_IQR_MULTIPLIER,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean the input, filter ADR, apply the IQR fence, and collapse identical profiles."""
    cleaned, stats = _prepare_cleaned_input(input_df)

    # Step 1: Keep paid bookings only. The zero-ADR business rule is applied at prediction time.
    adr_values = pd.to_numeric(cleaned[TARGET], errors="raise")
    nonpositive_mask = adr_values <= 0
    n_nonpositive_adr = int(nonpositive_mask.sum())
    paid = cleaned.loc[~nonpositive_mask].copy()

    # Step 2: Calculate the IQR bounds using paid ADR values only.
    paid_adr = pd.to_numeric(paid[TARGET], errors="raise").astype(float)
    q1 = float(paid_adr.quantile(0.25))
    q3 = float(paid_adr.quantile(0.75))
    iqr = q3 - q1

    if iqr_multiplier is None:
        lower_bound = float(paid_adr.min())
        upper_bound = float(paid_adr.max())
        n_iqr_removed = 0
        filtered = paid.copy()
    else:
        if iqr_multiplier <= 0:
            raise ValueError(
                f"iqr_multiplier must be positive or None, got {iqr_multiplier}."
            )

        multiplier = float(iqr_multiplier)
        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr
        in_fence = (paid_adr >= lower_bound) & (paid_adr <= upper_bound)
        n_iqr_removed = int((~in_fence).sum())
        filtered = paid.loc[in_fence].copy()

    # Step 3: Keep the booking-time columns and target, then standardize text values.
    selected_columns = BOOKING_TIME_COLUMNS + [TARGET]
    selected = filtered[selected_columns].copy()
    for column in selected.columns:
        is_text = (
            pd.api.types.is_object_dtype(selected[column])
            or pd.api.types.is_string_dtype(selected[column])
        )
        if is_text:
            selected[column] = selected[column].astype("string").str.strip()

    # Step 4: Combine rows with identical booking-time inputs and average their ADR.
    grouped = selected.groupby(
        BOOKING_TIME_COLUMNS,
        dropna=False,
        sort=True,
    )[TARGET].agg(
        ADR="mean",
        _group_size="size",
        _n_unique_adr="nunique",
    )
    grouped = grouped.reset_index()

    n_multi_adr_groups = int((grouped["_n_unique_adr"] > 1).sum())
    n_collapsed_rows = len(grouped)
    collapsed = grouped[BOOKING_TIME_COLUMNS + [TARGET]].copy()

    duplicate_count = int(collapsed.duplicated(subset=BOOKING_TIME_COLUMNS).sum())
    if duplicate_count != 0:
        raise RuntimeError("Collapsed V2 dataset still contains duplicate booking-time keys.")

    summary: dict[str, Any] = {
        **stats,
        "n_nonpositive_adr_removed": n_nonpositive_adr,
        "n_after_positive_adr": len(paid),
        "iqr_multiplier": iqr_multiplier,
        "adr_q1": round(q1, 4),
        "adr_q3": round(q3, 4),
        "adr_iqr": round(iqr, 4),
        "iqr_lower_bound": round(lower_bound, 4),
        "iqr_upper_bound": round(upper_bound, 4),
        "n_iqr_outliers_removed": n_iqr_removed,
        "n_after_iqr_filter": len(filtered),
        "n_duplicate_rows_collapsed": len(filtered) - n_collapsed_rows,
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
    """Count test profiles that also occur in the training data."""
    train_profiles = set(
        train_df[BOOKING_TIME_COLUMNS].itertuples(index=False, name=None)
    )

    overlap_count = 0
    for profile in test_df[BOOKING_TIME_COLUMNS].itertuples(index=False, name=None):
        if profile in train_profiles:
            overlap_count += 1
    return overlap_count


def split_v2_train_test(
    collapsed_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split unique booking profiles and confirm that train and test do not overlap."""
    duplicate_count = int(collapsed_df.duplicated(subset=BOOKING_TIME_COLUMNS).sum())
    if duplicate_count != 0:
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
        raise RuntimeError(
            f"Expected 0 overlapping profiles across train/test, got {overlap}."
        )
    return train_df, test_df


def _format_booking_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply stateless formatting and keep the booking-time inputs plus ADR."""
    prepared, _ = _prepare_cleaned_input(df)
    columns_to_keep = BOOKING_TIME_COLUMNS + [TARGET]
    selected = prepared[columns_to_keep].copy()

    for column in selected.columns:
        is_text = (
            pd.api.types.is_object_dtype(selected[column])
            or pd.api.types.is_string_dtype(selected[column])
        )
        if is_text:
            selected[column] = selected[column].astype("string").str.strip()

    return selected.reset_index(drop=True)


def build_v2_zero_leakage_splits(
    cleaned_df: pd.DataFrame,
    train_indices: list[int],
    test_indices: list[int],
    *,
    iqr_multiplier: float | None = DEFAULT_IQR_MULTIPLIER,
    grouping_mode: str = "v2",
    feature_contract: str = "v2",
    leakage_mode: str = "strict",
    leakage_report_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build train/test data without allowing test targets to affect training preparation.

    The test rows remain untrimmed and unaveraged. Training rows are filtered and grouped
    using training data only, after removing any profiles that also appear in test features.
    """
    if feature_contract not in VALID_FEATURE_CONTRACTS:
        raise ValueError(f"Unsupported feature_contract {feature_contract!r}")
    if grouping_mode not in VALID_GROUPING_MODES:
        raise ValueError(f"Unsupported grouping_mode {grouping_mode!r}")
    train_index_set = set(train_indices)
    test_index_set = set(test_indices)
    if not train_index_set.isdisjoint(test_index_set):
        raise ValueError("train_indices and test_indices must be strictly disjoint.")

    # Step 1: Prepare the holdout exactly as provided: no target filtering or averaging.
    test_rows = cleaned_df.iloc[test_indices]
    test_df = _format_booking_frame(test_rows)

    # Step 2: Prepare training rows and remove profiles also present in the test features.
    train_rows = cleaned_df.iloc[train_indices]
    train_raw = _format_booking_frame(train_rows)
    test_profiles = set(
        test_df[BOOKING_TIME_COLUMNS].itertuples(index=False, name=None)
    )

    keep_train_rows = []
    for profile in train_raw[BOOKING_TIME_COLUMNS].itertuples(index=False, name=None):
        keep_train_rows.append(profile not in test_profiles)

    n_train_twins_dropped = len(train_raw) - sum(keep_train_rows)
    train_disjoint = train_raw.loc[keep_train_rows].reset_index(drop=True)

    # Step 3: Filter ADR, apply the IQR fence, and collapse profiles using train only.
    train_df, train_summary = build_v2_regression_dataset(
        train_disjoint,
        iqr_multiplier=iqr_multiplier,
    )

    overlap = count_overlapping_profiles(train_df, test_df)
    if overlap != 0:
        raise RuntimeError(f"Expected 0 overlapping profiles across train/test, got {overlap}.")

    X_tr_check = train_df.drop(columns=[TARGET])
    X_te_check = test_df.drop(columns=[TARGET])
    leakage_audit = run_leakage_checks(
        X_tr_check,
        X_te_check,
        train_df[TARGET],
        test_df[TARGET],
        feature_contract="v2",
        split_mode="v2",
        grouping_mode=grouping_mode,
        enforce_mode=leakage_mode,
        check_untrimmed_test=True,
    )
    if leakage_report_dir is not None:
        write_leakage_report(leakage_audit, leakage_report_dir)

    test_adr = pd.to_numeric(test_df[TARGET], errors="raise").astype(float)
    train_iqr_upper_bound = float(train_summary["iqr_upper_bound"])

    summary: dict[str, Any] = {
        "protocol": "v1_anchored_zero_preprocessing_leakage",
        "train_only_target_filtering": True,
        "test_untrimmed_and_unaveraged": True,
        "v1_train_rows_input": len(train_indices),
        "v1_test_rows_input": len(test_indices),
        "n_train_rows_removed_matching_test_profiles": n_train_twins_dropped,
        "train_summary": train_summary,
        "test_summary": {
            "n_rows": len(test_df),
            "n_nonpositive_adr": int((test_adr <= 0).sum()),
            "n_paid_adr": int((test_adr > 0).sum()),
            "n_above_train_iqr_upper_bound": int((test_adr > train_iqr_upper_bound).sum()),
            "adr_min": round(float(test_adr.min()), 4),
            "adr_median": round(float(test_adr.median()), 4),
            "adr_mean": round(float(test_adr.mean()), 4),
            "adr_max": round(float(test_adr.max()), 4),
        },
        "train_test_profile_overlap": overlap,
        "leakage_audit": leakage_audit,
    }
    return train_df, test_df, summary


def _clean_for_source_split(input_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw or pre-cleaned H2 input preserving source booking-time columns."""
    prepared, _ = _prepare_cleaned_input(input_df)
    for col in prepared.columns:
        if pd.api.types.is_object_dtype(prepared[col]) or pd.api.types.is_string_dtype(
            prepared[col]
        ):
            prepared[col] = prepared[col].astype("string").str.strip()
    return prepared.reset_index(drop=True)


def build_source_chronological_splits(
    input_df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    seed: int = 42,
    grouping_mode: str = "source",
    feature_contract: str = "source",
    drop_zero_adr: bool = True,
    n_splits: int = 4,
    min_train_checkout_days: int = 365,
    leakage_mode: str = "strict",
    leakage_report_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Run source's split-first chronological booking-date + checkout-embargo split.

    Triggered explicitly via ``--split-mode source``. Preserves source booking-time
    features under ``feature_contract="source"`` (with ``DepositType`` removed)
    or projects onto the V2 15-column schema under ``feature_contract="v2"``.
    """
    if feature_contract not in VALID_FEATURE_CONTRACTS:
        raise ValueError(f"Unsupported feature_contract {feature_contract!r}")
    if grouping_mode not in VALID_GROUPING_MODES:
        raise ValueError(f"Unsupported grouping_mode {grouping_mode!r}")

    cleaned = _clean_for_source_split(input_df)
    y_all = pd.to_numeric(cleaned[TARGET], errors="raise").astype(float)
    keep = y_all.notna()
    if drop_zero_adr:
        keep &= y_all > 0.0
    cleaned = cleaned.loc[keep].reset_index(drop=True)
    y = y_all.loc[keep].reset_index(drop=True).rename(TARGET)

    X = select_features_for_contract(
        cleaned, feature_contract=feature_contract, task="regression"
    )
    train_idx, test_idx, split_meta = split_source_chronological(
        X, y, test_size=test_size, seed=seed, grouping_mode=grouping_mode
    )
    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    leakage_audit = run_leakage_checks(
        X_train,
        X_test,
        y_train,
        y_test,
        feature_contract=feature_contract,
        split_mode="source",
        grouping_mode=grouping_mode,
        enforce_mode=leakage_mode,
        check_untrimmed_test=True,
    )
    split_audit = compute_split_audit(
        X,
        X_train,
        X_test,
        n_splits=n_splits,
        min_train_checkout_days=min_train_checkout_days,
        grouping_mode=grouping_mode,
        split_mode="source",
    )
    if leakage_report_dir is not None:
        write_leakage_report(leakage_audit, leakage_report_dir)
        write_split_audit_reports(split_audit, leakage_report_dir)

    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        {
            "split_meta": split_meta,
            "leakage_audit": leakage_audit,
            "split_audit": split_audit,
        },
    )


def build_and_save_v2_dataset(
    source_path: Path = CLEANED_H2_PATH,
    output_dir: Path = V2_DATA_DIR,
    v1_split_path: Path = V1_SPLIT_PATH,
    iqr_multiplier: float | None = DEFAULT_IQR_MULTIPLIER,
) -> dict[str, Any]:
    """Build zero-leakage V2 train/test splits anchored on V1 holdout and write metadata."""
    if source_path == RAW_H2_PATH:
        source_df = load_h2(source_path)
    else:
        source_df = pd.read_csv(source_path)

    source_sha = _sha256_file(source_path)
    v1_split = json.loads(v1_split_path.read_text(encoding="utf-8"))
    if v1_split.get("dataset_sha256") and v1_split["dataset_sha256"] != source_sha:
        raise ValueError(
            "Source dataset SHA-256 does not match train_test_split_v1.json dataset_sha256."
        )

    train_df, test_df, summary = build_v2_zero_leakage_splits(
        source_df,
        train_indices=v1_split["train_indices"],
        test_indices=v1_split["test_indices"],
        iqr_multiplier=iqr_multiplier,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / V2_TRAIN_PATH.name
    test_path = output_dir / V2_TEST_PATH.name
    metadata_path = output_dir / V2_METADATA_PATH.name

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    def _rel(path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(REPO_ROOT.resolve()))
        except ValueError:
            return str(resolved)

    metadata: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_version": "regression_v2_v1anchored_trainonly_3xiqr_untrimmed_test",
        "source_path": _rel(source_path),
        "source_sha256": source_sha,
        "v1_split_path": _rel(v1_split_path),
        "v1_split_sha256": _sha256_file(v1_split_path),
        "split": {
            "protocol": "v1_anchored_zero_preprocessing_leakage",
            "n_train": len(train_df),
            "n_test": len(test_df),
            "train_test_profile_overlap": 0,
            "v1_train_row_overlap_in_test": 0,
            "test_untrimmed": True,
        },
        "summary": summary,
        "files": {
            "train_csv": _rel(train_path),
            "test_csv": _rel(test_path),
            "train_sha256": _sha256_file(train_path),
            "test_sha256": _sha256_file(test_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = build_and_save_v2_dataset()
    print(json.dumps(meta, indent=2))
