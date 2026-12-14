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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_raw_without_dedup(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply repository cleaning rules to raw H2 WITHOUT dropping duplicates."""
    df = raw_df.copy()
    n_raw = len(df)

    missing_children = int(df["Children"].isna().sum())
    df["Children"] = pd.to_numeric(df["Children"], errors="raise").fillna(0)

    month_to_number = {calendar.month_name[m].lower(): m for m in range(1, 13)}
    month_numbers = (
        df["ArrivalDateMonth"].astype("string").str.strip().str.lower().map(month_to_number)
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
    """Run Steps 1-4: clean/standardize, filter ADR > 0, apply 3x IQR, drop cols, collapse."""
    cleaned, stats = _prepare_cleaned_input(input_df)

    # Step 2: Drop ADR <= 0 (complimentary/placeholder stays) before IQR and grouping.
    nonpositive_mask = pd.to_numeric(cleaned[TARGET], errors="raise") <= 0
    n_nonpositive_adr = int(nonpositive_mask.sum())
    paid = cleaned.loc[~nonpositive_mask].copy()

    # Step 3: Apply Tukey extreme-outlier IQR filter on paid ADR (default 3.0 * IQR).
    paid_adr = pd.to_numeric(paid[TARGET], errors="raise").astype(float)
    q1 = float(paid_adr.quantile(0.25))
    q3 = float(paid_adr.quantile(0.75))
    iqr = q3 - q1
    if iqr_multiplier is not None:
        if iqr_multiplier <= 0:
            raise ValueError(f"iqr_multiplier must be positive or None, got {iqr_multiplier}.")
        lower_bound = q1 - float(iqr_multiplier) * iqr
        upper_bound = q3 + float(iqr_multiplier) * iqr
        in_fence = (paid_adr >= lower_bound) & (paid_adr <= upper_bound)
        n_iqr_removed = int((~in_fence).sum())
        filtered = paid.loc[in_fence].copy()
    else:
        lower_bound = float(paid_adr.min())
        upper_bound = float(paid_adr.max())
        n_iqr_removed = 0
        filtered = paid.copy()

    # Step 4: Keep only the 15 retained booking-time inputs + ADR, then collapse twins.
    selected = filtered[BOOKING_TIME_COLUMNS + [TARGET]].copy()

    # Ensure clean string formatting on text categoricals so identical keys always match.
    for col in selected.columns:
        if pd.api.types.is_object_dtype(selected[col]) or pd.api.types.is_string_dtype(
            selected[col]
        ):
            selected[col] = selected[col].astype("string").str.strip()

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


def _format_booking_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply strictly stateless domain formatting (Agent/Children fills + string trim)."""
    prepared, _ = _prepare_cleaned_input(df)
    selected = prepared[BOOKING_TIME_COLUMNS + [TARGET]].copy()
    for col in selected.columns:
        if pd.api.types.is_object_dtype(selected[col]) or pd.api.types.is_string_dtype(
            selected[col]
        ):
            selected[col] = selected[col].astype("string").str.strip()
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
    """Build strictly leak-free V2 train/test splits anchored on locked holdout indices.

    - Holdout ``test_df`` uses ``cleaned_df.iloc[test_indices]`` UNTRIMMED and UNAVERAGED
      (keeps real ``ADR == 0`` stays and extreme high-ADR tail rows; zero target filtering).
    - ``train_df`` uses ONLY ``cleaned_df.iloc[train_indices]``:
        1. Drops train rows whose 15-column feature profile matches a test profile
           (feature-only check; never reads test ``ADR``) -> 0.00% train/test twin overlap.
        2. Drops ``ADR <= 0`` strictly on train only.
        3. Computes Tukey's ``3.0 x IQR`` fence strictly on train paid rows only.
        4. Collapses identical booking-time profiles by averaging ``ADR`` strictly on train.
    """
    if feature_contract not in VALID_FEATURE_CONTRACTS:
        raise ValueError(f"Unsupported feature_contract {feature_contract!r}")
    if grouping_mode not in VALID_GROUPING_MODES:
        raise ValueError(f"Unsupported grouping_mode {grouping_mode!r}")
    if not set(train_indices).isdisjoint(set(test_indices)):
        raise ValueError("train_indices and test_indices must be strictly disjoint.")

    # Step 1: Build untrimmed, unaveraged holdout test frame (stateless formatting only).
    test_df = _format_booking_frame(cleaned_df.iloc[test_indices])

    # Step 2: Build training frame strictly from train_indices (never touches test ADR).
    train_raw = _format_booking_frame(cleaned_df.iloc[train_indices])
    test_feature_keys = set(test_df[BOOKING_TIME_COLUMNS].itertuples(index=False, name=None))
    keep_train_mask = [
        row not in test_feature_keys
        for row in train_raw[BOOKING_TIME_COLUMNS].itertuples(index=False, name=None)
    ]
    n_train_twins_dropped_against_test = int(len(train_raw) - sum(keep_train_mask))
    train_disjoint = train_raw.loc[keep_train_mask].reset_index(drop=True)

    # Step 3: Apply ADR > 0, train-only 3.0x IQR, and train-only twin collapsing.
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
    upper_fence = float(train_summary["iqr_upper_bound"])
    summary: dict[str, Any] = {
        "protocol": "v1_anchored_zero_preprocessing_leakage",
        "train_only_target_filtering": True,
        "test_untrimmed_and_unaveraged": True,
        "v1_train_rows_input": len(train_indices),
        "v1_test_rows_input": len(test_indices),
        "n_train_rows_removed_matching_test_profiles": n_train_twins_dropped_against_test,
        "train_summary": train_summary,
        "test_summary": {
            "n_rows": len(test_df),
            "n_nonpositive_adr": int((test_adr <= 0).sum()),
            "n_paid_adr": int((test_adr > 0).sum()),
            "n_above_train_iqr_upper_bound": int((test_adr > upper_fence).sum()),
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
