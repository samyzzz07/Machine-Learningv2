"""Leakage prevention guards, dual-schema time helpers, and fold-safe transformers.

Supports both:
- Target V2 schema (``date`` + 14 booking-time features, ``grouping_mode="v2"``,
  ``feature_contract="v2"``)
- Source H2 schema (``ArrivalDateYear/Month/DayOfMonth`` + booking-time features,
  ``grouping_mode="source"``, ``feature_contract="source"`` with ``DepositType``
  and post-booking columns excluded from ADR regression)
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold, KFold
from sklearn.utils.validation import check_is_fitted


class LeakageViolationError(AssertionError):
    """Raised when a strict leakage check fails."""


# ---------------------------------------------------------------------------
# Leakage column registries & feature contracts
# ---------------------------------------------------------------------------

CLASSIFICATION_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "ReservationStatus",
        "ReservationStatusDate",
        "BookingChanges",
        "DaysInWaitingList",
        "AssignedRoomType",
    }
)

REGRESSION_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "ADR",
        "ReservationStatus",
        "ReservationStatusDate",
        "IsCanceled",
        "BookingChanges",
        "DaysInWaitingList",
        "AssignedRoomType",
        "DepositType",
    }
)

V2_REGRESSION_LEAKAGE_COLUMNS: frozenset[str] = REGRESSION_LEAKAGE_COLUMNS | frozenset(
    {
        "RequiredCarParkingSpaces",
        "TotalOfSpecialRequests",
    }
)

CLUSTERING_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
        "ADR",
        "BookingChanges",
        "DaysInWaitingList",
        "AssignedRoomType",
    }
)

V2_BOOKING_KEY_COLUMNS: tuple[str, ...] = (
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
)

SOURCE_BOOKING_KEY_COLUMNS: tuple[str, ...] = (
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateDayOfMonth",
    "StaysInWeekNights",
    "StaysInWeekendNights",
    "Adults",
    "Children",
    "Babies",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "ADR",
)

V2_FEATURE_COLUMNS: tuple[str, ...] = V2_BOOKING_KEY_COLUMNS
SOURCE_EXCLUDED_REGRESSION_COLUMNS: frozenset[str] = REGRESSION_LEAKAGE_COLUMNS | frozenset(
    {"Company"}
)

VALID_GROUPING_MODES: tuple[str, ...] = ("v2", "source")
VALID_FEATURE_CONTRACTS: tuple[str, ...] = ("v2", "source")
VALID_SPLIT_MODES: tuple[str, ...] = ("v2", "source")

_MONTH_NUMBERS: dict[str, int] = {
    name: idx
    for idx, name in enumerate(
        (
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ),
        start=1,
    )
}


def leakage_columns_for_task(
    task: Literal["classification", "regression", "clustering"] = "regression",
    feature_contract: Literal["v2", "source"] = "v2",
) -> frozenset[str]:
    """Return forbidden/leakage columns for *task* and *feature_contract*."""
    if task == "classification":
        return CLASSIFICATION_LEAKAGE_COLUMNS
    if task == "clustering":
        return CLUSTERING_LEAKAGE_COLUMNS
    if task == "regression":
        if feature_contract == "v2":
            return V2_REGRESSION_LEAKAGE_COLUMNS
        if feature_contract == "source":
            return REGRESSION_LEAKAGE_COLUMNS
        raise ValueError(
            f"Unsupported feature_contract {feature_contract!r}; expected 'v2' or 'source'."
        )
    raise ValueError(f"Unsupported task {task!r}.")


def select_features_for_contract(
    frame: pd.DataFrame,
    *,
    feature_contract: str = "v2",
    task: str = "regression",
) -> pd.DataFrame:
    """Project *frame* onto allowed predictors for *feature_contract*."""
    if feature_contract not in VALID_FEATURE_CONTRACTS:
        raise ValueError(
            f"Unsupported feature_contract {feature_contract!r}; expected 'v2' or 'source'."
        )
    if task != "regression":
        excluded = leakage_columns_for_task(task, feature_contract=feature_contract)  # type: ignore[arg-type]
        kept = [c for c in frame.columns if c not in excluded]
        return frame[kept].copy()
    if feature_contract == "v2":
        kept = [c for c in V2_FEATURE_COLUMNS if c in frame.columns]
        return frame[kept].copy()
    # "source" contract excludes REGRESSION_LEAKAGE_COLUMNS (incl. DepositType) and Company,
    # while retaining Country, DistributionChannel, parking spaces, and special requests.
    kept = [c for c in frame.columns if c not in SOURCE_EXCLUDED_REGRESSION_COLUMNS]
    return frame[kept].copy()


def validate_feature_contract(
    X: pd.DataFrame,
    *,
    task: str = "regression",
    feature_contract: str = "v2",
) -> dict[str, Any]:
    """Check that *X* satisfies *feature_contract* and contains no leakage/target columns."""
    if feature_contract not in VALID_FEATURE_CONTRACTS:
        raise ValueError(
            f"Unsupported feature_contract {feature_contract!r}; expected 'v2' or 'source'."
        )
    forbidden_set = leakage_columns_for_task(task, feature_contract=feature_contract)  # type: ignore[arg-type]
    present = set(X.columns)
    present_forbidden = sorted(present & set(forbidden_set))
    unexpected: list[str] = []
    missing_v2: list[str] = []
    if task == "regression" and feature_contract == "v2":
        allowed = set(V2_FEATURE_COLUMNS)
        unexpected = sorted(present - allowed - set(forbidden_set))
        missing_v2 = [c for c in V2_FEATURE_COLUMNS if c not in present]

    passed = not present_forbidden and not unexpected and not missing_v2
    details_parts: list[str] = []
    if present_forbidden:
        details_parts.append(f"forbidden={present_forbidden}")
    if unexpected:
        details_parts.append(f"unexpected={unexpected}")
    if missing_v2:
        details_parts.append(f"missing_v2={missing_v2}")
    return {
        "name": "feature_contract",
        "status": "PASS" if passed else "FAIL",
        "details": "; ".join(details_parts)
        if details_parts
        else f"Zero leakage columns; DepositType excluded ({feature_contract} contract).",
        "metrics": {
            "feature_contract": feature_contract,
            "n_columns": int(X.shape[1]),
            "forbidden_found": present_forbidden,
            "unexpected_columns": unexpected,
            "missing_required_columns": missing_v2,
            "deposit_type_present": "DepositType" in present,
        },
    }


# ---------------------------------------------------------------------------
# Duplicate detection & booking-key grouping
# ---------------------------------------------------------------------------


def _hashable_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize nullable string/category columns for deterministic row hashing."""
    out = pd.DataFrame(index=frame.index)
    for col in frame.columns:
        ser = frame[col]
        if pd.api.types.is_numeric_dtype(ser) or pd.api.types.is_datetime64_any_dtype(ser):
            out[col] = ser
        else:
            out[col] = ser.astype("string").str.strip().fillna("__NA__")
    return out


def duplicate_groups(frame: pd.DataFrame) -> np.ndarray:
    """Return integer group IDs per row; identical rows share one group ID."""
    if len(frame) == 0:
        return np.empty(0, dtype="int64")
    hashed = pd.util.hash_pandas_object(_hashable_frame(frame), index=False)
    codes, _ = pd.factorize(hashed, sort=False)
    return codes.astype("int64")


def near_duplicate_groups(
    frame: pd.DataFrame,
    *,
    grouping_mode: str = "v2",
) -> np.ndarray:
    """Return booking-key group IDs under ``grouping_mode`` ('v2' or 'source')."""
    if grouping_mode not in VALID_GROUPING_MODES:
        raise ValueError(
            f"Unsupported grouping_mode {grouping_mode!r}; expected 'v2' or 'source'."
        )
    if len(frame) == 0:
        return np.empty(0, dtype="int64")

    if grouping_mode == "v2":
        available = [c for c in V2_BOOKING_KEY_COLUMNS if c in frame.columns]
    else:
        available = [c for c in SOURCE_BOOKING_KEY_COLUMNS if c in frame.columns]
        if (
            "date" in frame.columns
            and not {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"}.issubset(
                frame.columns
            )
        ):
            available = ["date"] + available

    if len(available) < 3:
        fallback_cols = [c for c in frame.columns if c != "ADR"]
        target_frame = frame[fallback_cols] if fallback_cols else frame
        return duplicate_groups(target_frame)

    hashed = pd.util.hash_pandas_object(_hashable_frame(frame[available]), index=False)
    codes, _ = pd.factorize(hashed, sort=False)
    return codes.astype("int64")


def assert_disjoint_splits(
    groups_a: np.ndarray,
    groups_b: np.ndarray,
    *,
    label_a: str = "train",
    label_b: str = "test",
) -> None:
    """Raise ``LeakageViolationError`` if any group ID appears on both sides."""
    overlap = set(np.unique(groups_a)) & set(np.unique(groups_b))
    if overlap:
        sample = sorted(int(v) if isinstance(v, (np.integer, int)) else str(v) for v in overlap)[:5]
        raise LeakageViolationError(
            f"Duplicate-group leakage between {label_a} and {label_b}: "
            f"{len(overlap)} group(s) appear on both sides (sample={sample})."
        )


def count_duplicates(
    frame: pd.DataFrame,
    groups: np.ndarray | None = None,
) -> dict[str, int]:
    """Return exact-duplicate and unique-group counts for *frame*."""
    raw_row_count = len(frame)
    if raw_row_count == 0:
        return {
            "raw_row_count": 0,
            "exact_duplicates_removed": 0,
            "conflicting_label_duplicates": 0,
            "deduplicated_row_count": 0,
            "unique_group_count": 0,
        }
    hashed = pd.util.hash_pandas_object(_hashable_frame(frame), index=False)
    dup_mask = hashed.duplicated(keep="first").to_numpy(dtype=bool)
    exact_removed = int(dup_mask.sum())
    grp_arr = groups if groups is not None else duplicate_groups(frame)
    return {
        "raw_row_count": raw_row_count,
        "exact_duplicates_removed": exact_removed,
        "conflicting_label_duplicates": 0,
        "deduplicated_row_count": int(raw_row_count - exact_removed),
        "unique_group_count": int(len(np.unique(grp_arr))),
    }


def detect_feature_only_duplicates(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
) -> int:
    """Count distinct feature hashes associated with conflicting target values."""
    if len(X) == 0:
        return 0
    hashed = pd.util.hash_pandas_object(_hashable_frame(X), index=False)
    y_ser = pd.Series(np.asarray(y), index=X.index)
    grp_nunique = y_ser.groupby(hashed, sort=False).nunique(dropna=False)
    return int((grp_nunique > 1).sum())


# ---------------------------------------------------------------------------
# Dual-schema date reconstruction helpers
# ---------------------------------------------------------------------------


def arrival_dates_from_features(frame: pd.DataFrame) -> pd.Series | None:
    """Reconstruct stay arrival date from either ``date`` or ``ArrivalDate*`` columns."""
    if "date" in frame.columns:
        ser = frame["date"]
        if pd.api.types.is_datetime64_any_dtype(ser):
            dates = pd.to_datetime(ser, errors="coerce")
        else:
            dates = pd.to_datetime(ser.astype("string").str.strip(), errors="coerce")
        if dates.isna().any():
            return None
        return pd.Series(dates, index=frame.index, name="arrival_date")

    required = {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"}
    if not required.issubset(frame.columns):
        return None
    month = frame["ArrivalDateMonth"]
    if pd.api.types.is_numeric_dtype(month):
        month_numbers = pd.to_numeric(month, errors="coerce")
    else:
        month_numbers = month.astype("string").str.strip().str.title().map(_MONTH_NUMBERS)
    parts = pd.DataFrame(
        {
            "year": pd.to_numeric(frame["ArrivalDateYear"], errors="coerce"),
            "month": pd.to_numeric(month_numbers, errors="coerce"),
            "day": pd.to_numeric(frame["ArrivalDateDayOfMonth"], errors="coerce"),
        },
        index=frame.index,
    )
    if parts.isna().any().any():
        return None
    dates = pd.to_datetime(parts.astype("int64"), errors="coerce")
    if dates.isna().any():
        return None
    return pd.Series(dates, index=frame.index, name="arrival_date")


def booking_dates_from_features(frame: pd.DataFrame) -> pd.Series | None:
    """Reconstruct ``booking_date = arrival_date - LeadTime`` (days)."""
    arrival = arrival_dates_from_features(frame)
    if arrival is None or "LeadTime" not in frame.columns:
        return None
    lead_time = pd.to_numeric(frame["LeadTime"], errors="coerce")
    if lead_time.isna().any():
        return None
    booking = arrival - pd.to_timedelta(np.rint(lead_time.to_numpy(dtype=float)), unit="D")
    return pd.Series(booking, index=frame.index, name="booking_date")


def checkout_dates_from_features(frame: pd.DataFrame) -> pd.Series | None:
    """Reconstruct ``checkout_date = arrival_date + total_nights`` (days)."""
    arrival = arrival_dates_from_features(frame)
    if arrival is None:
        return None
    required = {"StaysInWeekendNights", "StaysInWeekNights"}
    if not required.issubset(frame.columns):
        return None
    weekend = pd.to_numeric(frame["StaysInWeekendNights"], errors="coerce")
    week = pd.to_numeric(frame["StaysInWeekNights"], errors="coerce")
    if weekend.isna().any() or week.isna().any():
        return None
    total_nights = np.rint((weekend + week).to_numpy(dtype=float))
    checkout = arrival + pd.to_timedelta(total_nights, unit="D")
    return pd.Series(checkout, index=frame.index, name="checkout_date")


# ---------------------------------------------------------------------------
# Leakage-safe splitters (chronological holdout, ForwardChainingSplit, GroupKFold)
# ---------------------------------------------------------------------------


def chronological_holdout_indices(
    dates: pd.Series | np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.2,
    *,
    checkout_dates: pd.Series | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split latest ``test_size`` fraction by calendar cutoff with optional checkout embargo."""
    date_values = pd.to_datetime(pd.Series(dates)).to_numpy()
    group_arr = np.asarray(groups)
    if len(date_values) != len(group_arr):
        raise ValueError("dates and groups must have the same length")
    if np.isnat(date_values).any():
        raise ValueError("chronological split requires complete dates")

    checkout_values: np.ndarray | None = None
    if checkout_dates is not None:
        checkout_values = pd.to_datetime(pd.Series(checkout_dates)).to_numpy()
        if len(checkout_values) != len(date_values):
            raise ValueError("checkout_dates and dates must have the same length")
        if np.isnat(checkout_values).any():
            raise ValueError("chronological split requires complete checkout_dates")

    n_rows = len(date_values)
    n_test = int(round(n_rows * float(test_size)))
    if not 0 < n_test < n_rows:
        raise ValueError(
            f"test_size={test_size!r} leaves no rows on one side of a {n_rows}-row split"
        )

    ordered = np.argsort(date_values, kind="mergesort")
    cut_date = date_values[ordered[n_rows - n_test]]
    test_mask = date_values >= cut_date
    train_mask = ~test_mask

    if checkout_values is not None:
        train_mask = train_mask & (checkout_values < cut_date)
        if train_mask.any() and test_mask.any():
            overlap = np.intersect1d(
                np.unique(group_arr[train_mask]),
                np.unique(group_arr[test_mask]),
            )
            if len(overlap):
                test_mask &= ~np.isin(group_arr, overlap)
    else:
        sides = pd.DataFrame({"group": group_arr, "test": test_mask})
        straddling = sides.groupby("group")["test"].nunique() > 1
        if bool(straddling.any()):
            test_mask &= ~np.isin(group_arr, straddling[straddling].index.to_numpy())
        train_mask = ~test_mask

    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("chronological split produced an empty side")
    return train_idx, test_idx


def group_holdout_indices(
    groups: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
    y: pd.Series | np.ndarray | None = None,
    *,
    dates: pd.Series | np.ndarray | None = None,
    checkout_dates: pd.Series | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positional ``(train_idx, test_idx)`` with whole groups on each side."""
    if dates is not None:
        return chronological_holdout_indices(
            dates, groups, test_size=test_size, checkout_dates=checkout_dates
        )
    del y
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(int(round(1.0 / test_size)), n_groups))
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    features = np.zeros((len(groups), 1))
    train_idx, test_idx = next(iter(splitter.split(features, None, groups)))
    return np.asarray(train_idx), np.asarray(test_idx)


class ForwardChainingSplit:
    """Expanding-window time-ordered CV with checkout embargo & burn-in."""

    def __init__(
        self,
        dates: pd.Series | np.ndarray,
        n_splits: int = 4,
        *,
        checkout_dates: pd.Series | np.ndarray | None = None,
        min_train_checkout_days: int = 365,
    ) -> None:
        values = pd.to_datetime(pd.Series(dates)).to_numpy()
        if np.isnat(values).any():
            raise ValueError("ForwardChainingSplit requires complete dates")
        self.dates_ = values
        self.checkout_dates_: np.ndarray | None = None
        if checkout_dates is not None:
            chk_values = pd.to_datetime(pd.Series(checkout_dates)).to_numpy()
            if len(chk_values) != len(values):
                raise ValueError("ForwardChainingSplit checkout_dates must align with dates")
            if np.isnat(chk_values).any():
                raise ValueError("ForwardChainingSplit requires complete checkout_dates")
            self.checkout_dates_ = chk_values
        self.n_splits = max(2, int(n_splits))
        self.min_train_checkout_days = max(0, int(min_train_checkout_days))
        self.last_fold_diagnostics_: list[dict[str, Any]] = []

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        del X, y, groups
        return self.n_splits

    def _build_burn_in_fold_bounds(
        self,
        dates: np.ndarray,
        checkout_dates: np.ndarray,
        group_arr: np.ndarray | None,
    ) -> list[tuple[np.datetime64, np.datetime64 | None]] | None:
        if self.min_train_checkout_days <= 0 or len(dates) == 0:
            return None
        min_chk = pd.Timestamp(checkout_dates.min())
        burn_in_floor = np.datetime64(
            min_chk + pd.Timedelta(days=int(self.min_train_checkout_days) + 1)
        )
        post_burn_dates = np.sort(dates[dates > burn_in_floor])
        n_post = len(post_burn_dates)
        if n_post < max(self.n_splits * 2, 8):
            return None

        bounds: list[tuple[np.datetime64, np.datetime64 | None]] = []
        prev_cut: np.datetime64 | None = None
        cut_starts: list[np.datetime64] = []
        for fold in range(self.n_splits):
            pos = int(np.floor(n_post * fold / self.n_splits))
            cand = post_burn_dates[min(pos, n_post - 1)]
            if prev_cut is not None and cand <= prev_cut:
                nxt_pos = int(np.searchsorted(post_burn_dates, prev_cut, side="right"))
                if nxt_pos >= n_post:
                    return None
                cand = post_burn_dates[nxt_pos]
            cut_starts.append(cand)
            prev_cut = cand

        for fold in range(self.n_splits):
            t_k = cut_starts[fold]
            t_next = cut_starts[fold + 1] if fold < self.n_splits - 1 else None
            train_mask = (dates < t_k) & (checkout_dates < t_k)
            val_mask = (dates >= t_k) & (dates < t_next) if t_next is not None else (dates >= t_k)
            train_idx = np.flatnonzero(train_mask)
            if group_arr is not None and len(train_idx):
                seen = np.unique(group_arr[train_idx])
                val_mask &= ~np.isin(group_arr, seen)
            val_idx = np.flatnonzero(val_mask)
            if len(train_idx) < 5 or len(val_idx) == 0:
                return None
            chk_span = int(
                (
                    pd.Timestamp(checkout_dates[train_idx].max())
                    - pd.Timestamp(checkout_dates[train_idx].min())
                ).days
            )
            if chk_span < int(self.min_train_checkout_days):
                return None
            bounds.append((t_k, t_next))
        return bounds

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
        del y
        dates = self.dates_
        checkout_dates = self.checkout_dates_
        n_rows = len(dates)
        if X is not None and not (hasattr(X, "shape") and len(X.shape) == 2):
            if len(X) != n_rows:
                raise ValueError("ForwardChainingSplit dates do not align with X")
        group_arr = None if groups is None else np.asarray(groups)
        ordered = np.argsort(dates, kind="mergesort")
        sorted_dates = dates[ordered]
        self.last_fold_diagnostics_ = []

        def _fmt(ts: Any) -> str:
            return pd.Timestamp(ts).strftime("%Y-%m-%d")

        burn_in_bounds = (
            self._build_burn_in_fold_bounds(dates, checkout_dates, group_arr)
            if checkout_dates is not None
            else None
        )
        burn_in_applied = burn_in_bounds is not None

        for fold in range(self.n_splits):
            if checkout_dates is not None:
                if burn_in_bounds is not None:
                    t_k, t_next = burn_in_bounds[fold]
                else:
                    train_end = max(int(np.floor(n_rows * (fold + 1) / (self.n_splits + 1))), 1)
                    val_end = min(
                        max(
                            int(np.floor(n_rows * (fold + 2) / (self.n_splits + 1))),
                            train_end + 1,
                        ),
                        n_rows,
                    )
                    t_k = sorted_dates[min(train_end, n_rows - 1)]
                    t_next = (
                        sorted_dates[val_end]
                        if (fold < self.n_splits - 1 and val_end < n_rows)
                        else None
                    )
                pre_train_mask = dates < t_k
                embargo_mask = pre_train_mask & (checkout_dates >= t_k)
                train_mask = pre_train_mask & (checkout_dates < t_k)
                val_mask = (
                    (dates >= t_k) & (dates < t_next) if t_next is not None else (dates >= t_k)
                )
                train_idx = np.flatnonzero(train_mask)
                if group_arr is not None and len(train_idx):
                    seen = np.unique(group_arr[train_idx])
                    val_mask &= ~np.isin(group_arr, seen)
                val_idx = np.flatnonzero(val_mask)
                if len(train_idx) == 0 or len(val_idx) == 0:
                    continue

                chk_min = checkout_dates[train_idx].min()
                chk_max = checkout_dates[train_idx].max()
                chk_span_days = int((pd.Timestamp(chk_max) - pd.Timestamp(chk_min)).days)
                self.last_fold_diagnostics_.append(
                    {
                        "fold": fold + 1,
                        "cutoff_booking_date": _fmt(t_k),
                        "pre_embargo_train_rows": int(pre_train_mask.sum()),
                        "embargoed_train_rows": int(embargo_mask.sum()),
                        "train_rows": int(len(train_idx)),
                        "val_rows": int(len(val_idx)),
                        "train_booking_min": _fmt(dates[train_idx].min()),
                        "train_booking_max": _fmt(dates[train_idx].max()),
                        "train_checkout_min": _fmt(chk_min),
                        "train_checkout_max": _fmt(chk_max),
                        "train_checkout_span_days": chk_span_days,
                        "min_train_checkout_days": int(self.min_train_checkout_days),
                        "burn_in_applied": bool(burn_in_applied),
                        "val_booking_min": _fmt(dates[val_idx].min()),
                        "val_booking_max": _fmt(dates[val_idx].max()),
                        "val_checkout_min": _fmt(checkout_dates[val_idx].min()),
                        "val_checkout_max": _fmt(checkout_dates[val_idx].max()),
                    }
                )
                yield train_idx, val_idx
            else:
                train_end = max(int(np.floor(n_rows * (fold + 1) / (self.n_splits + 1))), 1)
                val_end = min(
                    max(
                        int(np.floor(n_rows * (fold + 2) / (self.n_splits + 1))),
                        train_end + 1,
                    ),
                    n_rows,
                )
                cut = sorted_dates[train_end - 1]
                next_cut = sorted_dates[val_end - 1]
                train_idx = np.flatnonzero(dates <= cut)
                val_mask = (dates > cut) & (dates <= next_cut)
                if group_arr is not None and len(train_idx):
                    seen = np.unique(group_arr[train_idx])
                    val_mask &= ~np.isin(group_arr, seen)
                val_idx = np.flatnonzero(val_mask)
                if len(train_idx) == 0 or len(val_idx) == 0:
                    continue
                yield train_idx, val_idx


def get_cv_splitter(
    cv_mode: str = "kfold",
    *,
    n_splits: int = 5,
    dates: pd.Series | np.ndarray | None = None,
    checkout_dates: pd.Series | np.ndarray | None = None,
    min_train_checkout_days: int = 365,
    seed: int = 42,
) -> Any:
    """Return CV splitter for ``cv_mode`` in {'kfold', 'group_kfold', 'forward_chaining'}."""
    if cv_mode == "kfold":
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if cv_mode == "group_kfold":
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if cv_mode == "forward_chaining":
        if dates is None:
            raise ValueError("forward_chaining cv_mode requires booking/arrival dates.")
        return ForwardChainingSplit(
            dates,
            n_splits=n_splits,
            checkout_dates=checkout_dates,
            min_train_checkout_days=min_train_checkout_days,
        )
    raise ValueError(
        f"Unsupported cv_mode {cv_mode!r}; expected 'kfold', 'group_kfold', or 'forward_chaining'."
    )


def split_source_chronological(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    test_size: float = 0.2,
    seed: int = 42,
    grouping_mode: str = "source",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split *X*/*y* chronologically by ``booking_date`` with checkout embargo."""
    key_frame = X.copy()
    if grouping_mode == "source" and "ADR" not in key_frame.columns:
        key_frame["ADR"] = np.asarray(y, dtype="float64")
    groups = near_duplicate_groups(key_frame, grouping_mode=grouping_mode)
    exact_groups = duplicate_groups(X)
    book_dates = booking_dates_from_features(X)
    chk_dates = checkout_dates_from_features(X)
    if book_dates is None:
        # Fallback to arrival dates when LeadTime is unavailable
        book_dates = arrival_dates_from_features(X)

    train_idx, test_idx = group_holdout_indices(
        groups,
        test_size=test_size,
        seed=seed,
        y=y,
        dates=book_dates,
        checkout_dates=chk_dates,
    )
    assert_disjoint_splits(
        groups[train_idx], groups[test_idx], label_a="train", label_b="holdout"
    )
    assert_disjoint_splits(
        exact_groups[train_idx],
        exact_groups[test_idx],
        label_a="train (exact)",
        label_b="holdout (exact)",
    )
    meta: dict[str, Any] = {
        "split_mode": "source",
        "grouping_mode": grouping_mode,
        "used_chronology": book_dates is not None,
        "used_checkout_embargo": chk_dates is not None and book_dates is not None,
        "n_input_rows": int(len(X)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_embargoed": int(len(X) - len(train_idx) - len(test_idx)),
    }
    return train_idx, test_idx, meta


# ---------------------------------------------------------------------------
# Fold-safe transformers (QuantileClipper, FoldSafeTargetEncoder, OTB, Priors)
# ---------------------------------------------------------------------------


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to training-fold quantiles while protecting trend columns."""

    PROTECTED_COLUMNS: frozenset[str] = frozenset(
        {
            "ArrivalDateYear",
            "days_since_start",
            "ArrivalDaysSinceStart",
            "BookingDaysSinceStart",
        }
    )

    def __init__(self, lower: float = 0.001, upper: float = 0.999) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X: Any, y: Any = None) -> QuantileClipper:
        del y
        values = np.asarray(X, dtype="float64")
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        self.lower_ = np.nanquantile(values, self.lower, axis=0)
        self.upper_ = np.nanquantile(values, self.upper, axis=0)
        names: list[str] = []
        if hasattr(X, "columns"):
            names = [str(c) for c in X.columns]
        elif hasattr(self, "feature_names_in_"):
            names = [str(c) for c in self.feature_names_in_]
        self.protected_mask_ = (
            np.array([c in self.PROTECTED_COLUMNS for c in names], dtype=bool)
            if names and len(names) == values.shape[1]
            else np.zeros(values.shape[1], dtype=bool)
        )
        if self.protected_mask_.any():
            self.lower_ = np.where(self.protected_mask_, -np.inf, self.lower_)
            self.upper_ = np.where(self.protected_mask_, np.inf, self.upper_)
        self.n_features_in_ = values.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "lower_")
        values = np.asarray(X, dtype="float64")
        return np.clip(values, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def _normalize_te_keys(series: pd.Series) -> np.ndarray:
    s = series.astype("string").str.strip().fillna("__MISSING__")
    s = s.replace(
        {
            "": "__MISSING__",
            "NULL": "__MISSING__",
            "nan": "__MISSING__",
            "None": "__MISSING__",
            "<NA>": "__MISSING__",
        }
    )
    return s.to_numpy(dtype=object)


def _smoothed_category_stats(
    keys: np.ndarray,
    target: np.ndarray,
    smoothing: float,
    global_mean: float,
    global_median: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    finite = np.isfinite(target)
    if not finite.any():
        return {}, {}, {}
    grp = (
        pd.DataFrame({"k": keys[finite], "y": target[finite]})
        .groupby("k", sort=False)["y"]
        .agg(["count", "mean", "median"])
    )
    m = max(float(smoothing), 0.0)
    counts = grp["count"].to_numpy(dtype="float64")
    means = (counts * grp["mean"].to_numpy(dtype="float64") + m * global_mean) / np.maximum(
        counts + m, 1e-12
    )
    medians = (counts * grp["median"].to_numpy(dtype="float64") + m * global_median) / np.maximum(
        counts + m, 1e-12
    )
    freqs = np.log1p(counts)
    idx = [str(k) for k in grp.index]
    return (
        dict(zip(idx, means.tolist(), strict=True)),
        dict(zip(idx, medians.tolist(), strict=True)),
        dict(zip(idx, freqs.tolist(), strict=True)),
    )


TARGET_ENCODED_COLUMNS: tuple[str, ...] = (
    "Agent",
    "MarketSegment",
    "ReservedRoomType",
    "Country",
)


def target_encoded_feature_names(
    cols: tuple[str, ...] | list[str] = TARGET_ENCODED_COLUMNS,
) -> tuple[str, ...]:
    names: list[str] = []
    for col in cols:
        names.extend((f"{col}__te_mean", f"{col}__te_median", f"{col}__te_freq"))
    return tuple(names)


class FoldSafeTargetEncoder(BaseEstimator, TransformerMixin):
    """Out-of-fold Bayesian-smoothed target encoder fitted strictly on training fold."""

    def __init__(
        self,
        cols: tuple[str, ...] | list[str] = TARGET_ENCODED_COLUMNS,
        smoothing: float = 50.0,
        n_splits: int = 5,
        random_state: int = 42,
        enabled: bool = True,
    ) -> None:
        self.cols = cols
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Any = None) -> FoldSafeTargetEncoder:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        if not self.enabled or y is None:
            self.active_cols_ = (
                [c for c in self.cols if c in frame.columns] if self.enabled else []
            )
            self.mappings_: dict[
                str, tuple[dict[str, float], dict[str, float], dict[str, float]]
            ] = {}
            self.global_mean_ = 0.0
            self.global_median_ = 0.0
            self.has_target_ = False
            return self

        self.active_cols_ = [c for c in self.cols if c in frame.columns]
        yt = np.asarray(y, dtype="float64")
        finite = np.isfinite(yt)
        self.global_mean_ = float(np.mean(yt[finite])) if finite.any() else 0.0
        self.global_median_ = float(np.median(yt[finite])) if finite.any() else 0.0
        self.has_target_ = True
        self.mappings_ = {}
        for col in self.active_cols_:
            keys = _normalize_te_keys(frame[col])
            self.mappings_[col] = _smoothed_category_stats(
                keys, yt, self.smoothing, self.global_mean_, self.global_median_
            )
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        self.fit(X, y)
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled or not self.has_target_ or not self.active_cols_:
            return self.transform(frame)

        yt = np.asarray(y, dtype="float64")
        n_rows = len(frame)
        mean_out = {
            c: np.full(n_rows, self.global_mean_, dtype="float64") for c in self.active_cols_
        }
        med_out = {
            c: np.full(n_rows, self.global_median_, dtype="float64") for c in self.active_cols_
        }
        freq_out = {c: np.zeros(n_rows, dtype="float64") for c in self.active_cols_}
        key_cache = {c: _normalize_te_keys(frame[c]) for c in self.active_cols_}

        groups = near_duplicate_groups(frame)
        n_unique = int(len(np.unique(groups))) if n_rows else 0
        if n_rows >= 2 and self.n_splits >= 2:
            if n_unique >= 2:
                k_splits = min(self.n_splits, n_unique)
                splits = GroupKFold(n_splits=k_splits).split(frame, yt, groups)
            else:
                k_splits = min(self.n_splits, n_rows)
                splits = KFold(
                    n_splits=k_splits, shuffle=True, random_state=self.random_state
                ).split(frame, yt)

            for tr_idx, va_idx in splits:
                tr_y = yt[tr_idx]
                tr_finite = np.isfinite(tr_y)
                g_mean = float(np.mean(tr_y[tr_finite])) if tr_finite.any() else self.global_mean_
                g_med = (
                    float(np.median(tr_y[tr_finite])) if tr_finite.any() else self.global_median_
                )
                for col in self.active_cols_:
                    m_map, md_map, f_map = _smoothed_category_stats(
                        key_cache[col][tr_idx], tr_y, self.smoothing, g_mean, g_med
                    )
                    va_keys = pd.Series(key_cache[col][va_idx], dtype=object)
                    mean_out[col][va_idx] = (
                        va_keys.map(m_map).fillna(g_mean).to_numpy(dtype="float64")
                    )
                    med_out[col][va_idx] = (
                        va_keys.map(md_map).fillna(g_med).to_numpy(dtype="float64")
                    )
                    freq_out[col][va_idx] = (
                        va_keys.map(f_map).fillna(0.0).to_numpy(dtype="float64")
                    )

        for col in self.active_cols_:
            frame[f"{col}__te_mean"] = pd.Series(mean_out[col], index=frame.index, dtype="float64")
            frame[f"{col}__te_median"] = pd.Series(med_out[col], index=frame.index, dtype="float64")
            frame[f"{col}__te_freq"] = pd.Series(freq_out[col], index=frame.index, dtype="float64")
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["mappings_", "active_cols_", "global_mean_", "global_median_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled:
            return frame
        for col in self.active_cols_:
            if col not in frame.columns:
                frame[f"{col}__te_mean"] = np.full(len(frame), self.global_mean_, dtype="float64")
                frame[f"{col}__te_median"] = np.full(
                    len(frame), self.global_median_, dtype="float64"
                )
                frame[f"{col}__te_freq"] = np.zeros(len(frame), dtype="float64")
                continue
            keys = pd.Series(_normalize_te_keys(frame[col]), index=frame.index, dtype=object)
            m_map, md_map, f_map = self.mappings_.get(col, ({}, {}, {}))
            frame[f"{col}__te_mean"] = keys.map(m_map).fillna(self.global_mean_).astype("float64")
            frame[f"{col}__te_median"] = (
                keys.map(md_map).fillna(self.global_median_).astype("float64")
            )
            frame[f"{col}__te_freq"] = keys.map(f_map).fillna(0.0).astype("float64")
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            cols = [c for c in input_features]
        elif hasattr(self, "feature_names_in_"):
            cols = list(self.feature_names_in_)
        else:
            cols = []
        active = getattr(self, "active_cols_", list(self.cols) if self.enabled else [])
        te_cols = list(target_encoded_feature_names(active)) if self.enabled else []
        return np.asarray(cols + [c for c in te_cols if c not in cols], dtype=object)


OTB_FEATURE_COLUMNS: tuple[str, ...] = (
    "otb_arrival_date_count",
    "otb_arrival_date_room_count",
    "otb_arrival_week_count",
    "otb_arrival_week_room_share",
    "otb_pickup_7d",
    "otb_pickup_14d",
    "otb_pickup_30d",
    "otb_market_segment_date_count",
    "otb_same_arrival_median_leadtime",
    "otb_yoy_pace_ratio",
)


def _per_row_booking_arrays(frame: pd.DataFrame) -> dict[str, Any] | None:
    """Extract non-target booking-calendar arrays (supports both ``date`` and ``ArrivalDate*``)."""
    arrival = arrival_dates_from_features(frame)
    if arrival is None or "LeadTime" not in frame.columns:
        return None
    if len(frame) == 0:
        return {
            "valid": np.zeros(0, dtype=bool),
            "b_days": np.zeros(0, dtype="int32"),
            "a_days": np.zeros(0, dtype="int32"),
            "a_year": np.zeros(0, dtype="int32"),
            "a_week": np.zeros(0, dtype="int16"),
            "room": np.zeros(0, dtype=object),
            "segment": np.zeros(0, dtype=object),
            "lead_time": np.zeros(0, dtype="float64"),
        }

    lt = pd.to_numeric(frame["LeadTime"], errors="coerce")
    valid = (arrival.notna() & lt.notna() & np.isfinite(lt)).to_numpy(dtype=bool)
    if not valid.any():
        return None

    arr_filled = arrival.fillna(pd.Timestamp("1970-01-01"))
    lt_filled = lt.fillna(0.0).to_numpy(dtype="float64")
    book_filled = arr_filled - pd.to_timedelta(np.rint(lt_filled), unit="D")
    a_days = arr_filled.to_numpy(dtype="datetime64[D]").astype("int64").astype("int32")
    b_days = book_filled.to_numpy(dtype="datetime64[D]").astype("int64").astype("int32")
    iso = arr_filled.dt.isocalendar()
    a_year = iso["year"].to_numpy(dtype="int32")
    a_week = iso["week"].to_numpy(dtype="int16")
    room = (
        _normalize_te_keys(frame["ReservedRoomType"])
        if "ReservedRoomType" in frame.columns
        else np.full(len(frame), "__MISSING__", dtype=object)
    )
    segment = (
        _normalize_te_keys(frame["MarketSegment"])
        if "MarketSegment" in frame.columns
        else np.full(len(frame), "__MISSING__", dtype=object)
    )
    return {
        "valid": valid,
        "b_days": b_days,
        "a_days": a_days,
        "a_year": a_year,
        "a_week": a_week,
        "room": room,
        "segment": segment,
        "lead_time": (a_days - b_days).astype("float64"),
    }


class CausalBookingLedger:
    """Read-only, non-target booking ledger for causal OTB pace queries."""

    def __init__(self, arrays: dict[str, Any]) -> None:
        v = np.asarray(arrays["valid"], dtype=bool)
        self.b_days = np.asarray(arrays["b_days"][v], dtype="int32")
        self.a_days = np.asarray(arrays["a_days"][v], dtype="int32")
        self.a_year = np.asarray(arrays["a_year"][v], dtype="int32")
        self.a_week = np.asarray(arrays["a_week"][v], dtype="int16")
        self.room = np.asarray(arrays["room"][v], dtype=object)
        self.segment = np.asarray(arrays["segment"][v], dtype=object)
        self.lead_time = np.asarray(arrays["lead_time"][v], dtype="float64")

    def __len__(self) -> int:
        return int(len(self.b_days))

    def slice_up_to(self, max_b_day: int) -> CausalBookingLedger:
        mask = self.b_days <= int(max_b_day)
        return CausalBookingLedger(
            {
                "valid": np.ones(int(mask.sum()), dtype=bool),
                "b_days": self.b_days[mask],
                "a_days": self.a_days[mask],
                "a_year": self.a_year[mask],
                "a_week": self.a_week[mask],
                "room": self.room[mask],
                "segment": self.segment[mask],
                "lead_time": self.lead_time[mask],
            }
        )

    def concat(self, other: CausalBookingLedger) -> CausalBookingLedger:
        if len(other) == 0:
            return self
        if len(self) == 0:
            return other
        n_total = len(self) + len(other)
        return CausalBookingLedger(
            {
                "valid": np.ones(n_total, dtype=bool),
                "b_days": np.concatenate([self.b_days, other.b_days]),
                "a_days": np.concatenate([self.a_days, other.a_days]),
                "a_year": np.concatenate([self.a_year, other.a_year]),
                "a_week": np.concatenate([self.a_week, other.a_week]),
                "room": np.concatenate([self.room, other.room]),
                "segment": np.concatenate([self.segment, other.segment]),
                "lead_time": np.concatenate([self.lead_time, other.lead_time]),
            }
        )

    def __deepcopy__(self, memo: Any) -> CausalBookingLedger:
        del memo
        return self


def build_causal_booking_ledger(frame: pd.DataFrame) -> CausalBookingLedger | None:
    """Construct a non-target :class:`CausalBookingLedger` from *frame*."""
    arrays = _per_row_booking_arrays(frame)
    if arrays is None:
        return None
    return CausalBookingLedger(arrays)


def _group_sorted_b_days(
    keys: np.ndarray,
    b_days: np.ndarray,
    extra: np.ndarray | None = None,
) -> tuple[dict[Any, np.ndarray], dict[Any, np.ndarray] | None]:
    n = len(b_days)
    if n == 0:
        return {}, ({} if extra is not None else None)
    order = np.lexsort((b_days, keys))
    sk = keys[order]
    sb = b_days[order]
    se = extra[order] if extra is not None else None
    breaks = np.flatnonzero(sk[1:] != sk[:-1]) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])
    b_map: dict[Any, np.ndarray] = {}
    e_map: dict[Any, np.ndarray] | None = {} if extra is not None else None
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        k = sk[s].item() if hasattr(sk[s], "item") else sk[s]
        b_map[k] = sb[s:e]
        if e_map is not None and se is not None:
            e_map[k] = se[s:e]
    return b_map, e_map


def _group_query_indices(keys: np.ndarray, valid_mask: np.ndarray) -> dict[Any, np.ndarray]:
    idx = np.flatnonzero(valid_mask)
    if len(idx) == 0:
        return {}
    k_sub = keys[idx]
    order = np.argsort(k_sub, kind="mergesort")
    sk = k_sub[order]
    si = idx[order]
    breaks = np.flatnonzero(sk[1:] != sk[:-1]) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(sk)]])
    out: dict[Any, np.ndarray] = {}
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        k = sk[s].item() if hasattr(sk[s], "item") else sk[s]
        out[k] = si[s:e]
    return out


class CausalBookingPaceTransformer(BaseEstimator, TransformerMixin):
    """Compute strictly causal on-the-books (OTB) booking pace & demand features.

    Reads only non-target booking attributes created strictly earlier than the
    query row's ``booking_date``; completely independent of ``IsCanceled`` and ``ADR``.
    """

    def __init__(
        self,
        booking_ledger: CausalBookingLedger | pd.DataFrame | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.booking_ledger = booking_ledger
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Any = None) -> CausalBookingPaceTransformer:
        del y
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        if not self.enabled:
            self.has_dates_ = False
            self.max_ledger_booking_date_ = -1
            self.ledger_: CausalBookingLedger | None = None
            return self

        arrays = _per_row_booking_arrays(frame)
        if arrays is None:
            self.has_dates_ = False
            self.max_ledger_booking_date_ = -1
            self.ledger_ = None
            return self

        fit_ledger = CausalBookingLedger(arrays)
        self.has_dates_ = len(fit_ledger) > 0
        if not self.has_dates_:
            self.max_ledger_booking_date_ = -1
            self.ledger_ = None
            return self

        max_fit_b = int(fit_ledger.b_days.max())
        self.max_ledger_booking_date_ = max_fit_b
        if self.booking_ledger is not None:
            if isinstance(self.booking_ledger, CausalBookingLedger):
                ext_ledger: CausalBookingLedger | None = self.booking_ledger
            elif isinstance(self.booking_ledger, pd.DataFrame):
                ext_ledger = build_causal_booking_ledger(self.booking_ledger)
            else:
                ext_ledger = None
            self.ledger_ = (
                ext_ledger.slice_up_to(max_fit_b) if ext_ledger is not None else fit_ledger
            )
        else:
            self.ledger_ = fit_ledger
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["has_dates_", "max_ledger_booking_date_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled:
            return frame

        n_rows = len(frame)
        out: dict[str, np.ndarray] = {
            col: np.zeros(n_rows, dtype="float64") for col in OTB_FEATURE_COLUMNS
        }
        out["otb_same_arrival_median_leadtime"] = np.full(n_rows, np.nan, dtype="float64")
        out["otb_yoy_pace_ratio"] = np.full(n_rows, np.nan, dtype="float64")

        arrays = _per_row_booking_arrays(frame) if (self.has_dates_ and n_rows > 0) else None
        if arrays is None or self.ledger_ is None:
            for col in OTB_FEATURE_COLUMNS:
                frame[col] = pd.Series(out[col], index=frame.index, dtype="float64")
            return frame

        q_valid = arrays["valid"]
        q_b = arrays["b_days"]
        q_a = arrays["a_days"]
        q_yr = arrays["a_year"]
        q_wk = arrays["a_week"]
        q_room = arrays["room"]
        q_seg = arrays["segment"]
        q_lt = arrays["lead_time"]

        extra_mask = q_valid & (q_b > int(self.max_ledger_booking_date_))
        if extra_mask.any():
            extra_ledger = CausalBookingLedger(
                {
                    "valid": extra_mask,
                    "b_days": q_b,
                    "a_days": q_a,
                    "a_year": q_yr,
                    "a_week": q_wk,
                    "room": q_room,
                    "segment": q_seg,
                    "lead_time": q_lt,
                }
            )
            ledger = self.ledger_.concat(extra_ledger)
        else:
            ledger = self.ledger_

        all_rooms = pd.Series(np.concatenate([ledger.room, q_room]), dtype=object)
        room_codes, _ = pd.factorize(all_rooms, sort=False)
        n_l = len(ledger)
        l_room_c = room_codes[:n_l].astype("int64")
        q_room_c = room_codes[n_l:].astype("int64")

        all_segs = pd.Series(np.concatenate([ledger.segment, q_seg]), dtype=object)
        seg_codes, _ = pd.factorize(all_segs, sort=False)
        l_seg_c = seg_codes[:n_l].astype("int64")
        q_seg_c = seg_codes[n_l:].astype("int64")

        l_a_key = ledger.a_days.astype("int64")
        q_a_key = q_a.astype("int64")
        a_b_map, _ = _group_sorted_b_days(l_a_key, ledger.b_days)
        for a_val, idx in _group_query_indices(q_a_key, q_valid).items():
            b_arr = a_b_map.get(a_val)
            if b_arr is None or len(b_arr) == 0:
                continue
            qb = q_b[idx]
            cnt = np.searchsorted(b_arr, qb, side="left")
            out["otb_arrival_date_count"][idx] = cnt.astype("float64")
            out["otb_pickup_7d"][idx] = (
                cnt - np.searchsorted(b_arr, qb - 7, side="left")
            ).astype("float64")
            out["otb_pickup_14d"][idx] = (
                cnt - np.searchsorted(b_arr, qb - 14, side="left")
            ).astype("float64")
            out["otb_pickup_30d"][idx] = (
                cnt - np.searchsorted(b_arr, qb - 30, side="left")
            ).astype("float64")
            has_prior = cnt > 0
            if has_prior.any():
                c_pos = cnt[has_prior]
                mid = c_pos // 2
                odd = (c_pos % 2) == 1
                med_b = np.where(
                    odd,
                    b_arr[mid],
                    0.5 * (b_arr[np.maximum(mid - 1, 0)] + b_arr[mid]),
                )
                out["otb_same_arrival_median_leadtime"][idx[has_prior]] = float(a_val) - med_b

        l_ar_key = (ledger.a_days.astype("int64") << 20) + l_room_c
        q_ar_key = (q_a.astype("int64") << 20) + q_room_c
        ar_b_map, _ = _group_sorted_b_days(l_ar_key, ledger.b_days)
        for ar_val, idx in _group_query_indices(q_ar_key, q_valid).items():
            b_arr = ar_b_map.get(ar_val)
            if b_arr is None or len(b_arr) == 0:
                continue
            cnt = np.searchsorted(b_arr, q_b[idx], side="left")
            out["otb_arrival_date_room_count"][idx] = cnt.astype("float64")
        out["otb_arrival_week_room_share"] = out["otb_arrival_date_room_count"] / (
            out["otb_arrival_date_count"] + 1.0
        )

        l_as_key = (ledger.a_days.astype("int64") << 20) + l_seg_c
        q_as_key = (q_a.astype("int64") << 20) + q_seg_c
        as_b_map, _ = _group_sorted_b_days(l_as_key, ledger.b_days)
        for as_val, idx in _group_query_indices(q_as_key, q_valid).items():
            b_arr = as_b_map.get(as_val)
            if b_arr is None or len(b_arr) == 0:
                continue
            cnt = np.searchsorted(b_arr, q_b[idx], side="left")
            out["otb_market_segment_date_count"][idx] = cnt.astype("float64")

        l_wk_key = (ledger.a_year.astype("int64") << 8) + ledger.a_week.astype("int64")
        q_wk_key = (q_yr.astype("int64") << 8) + q_wk.astype("int64")
        q_prev_wk_key = ((q_yr - 1).astype("int64") << 8) + q_wk.astype("int64")
        wk_b_map, wk_lt_map = _group_sorted_b_days(
            l_wk_key, ledger.b_days, extra=ledger.lead_time
        )
        for wk_val, idx in _group_query_indices(q_wk_key, q_valid).items():
            b_arr = wk_b_map.get(wk_val)
            if b_arr is None or len(b_arr) == 0:
                continue
            cnt = np.searchsorted(b_arr, q_b[idx], side="left")
            out["otb_arrival_week_count"][idx] = cnt.astype("float64")

        for prev_wk_val, idx in _group_query_indices(q_prev_wk_key, q_valid).items():
            b_arr = wk_b_map.get(prev_wk_val)
            if b_arr is None or len(b_arr) == 0 or wk_lt_map is None:
                continue
            lt_arr = wk_lt_map[prev_wk_val]
            qb = q_b[idx]
            qlt = q_lt[idx]
            b_cuts = np.searchsorted(b_arr, qb, side="left")
            has_hist = b_cuts > 0
            if not has_hist.any():
                continue
            n_hist_all = len(b_arr)
            full_mask = b_cuts == n_hist_all
            yoy_last_year = np.full(len(idx), np.nan, dtype="float64")
            if full_mask.any():
                lt_sorted = np.sort(lt_arr)
                lt_gt = n_hist_all - np.searchsorted(lt_sorted, qlt[full_mask], side="right")
                yoy_last_year[full_mask] = lt_gt.astype("float64")
            partial_positions = np.flatnonzero(has_hist & (~full_mask))
            for pos in partial_positions.tolist():
                c_end = int(b_cuts[pos])
                yoy_last_year[pos] = float(np.sum(lt_arr[:c_end] > qlt[pos]))
            valid_yoy = np.isfinite(yoy_last_year)
            if valid_yoy.any():
                q_sel = idx[valid_yoy]
                out["otb_yoy_pace_ratio"][q_sel] = (
                    out["otb_arrival_week_count"][q_sel] + 1.0
                ) / (yoy_last_year[valid_yoy] + 1.0)

        for col in OTB_FEATURE_COLUMNS:
            frame[col] = pd.Series(out[col], index=frame.index, dtype="float64")
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            cols = [c for c in input_features]
        elif hasattr(self, "feature_names_in_"):
            cols = list(self.feature_names_in_)
        else:
            cols = []
        if not self.enabled:
            return np.asarray(cols, dtype=object)
        return np.asarray(cols + [c for c in OTB_FEATURE_COLUMNS if c not in cols], dtype=object)


SETTLED_PRIOR_FEATURE_COLUMNS: tuple[str, ...] = (
    "season_prior_month_mean",
    "season_prior_month_room_mean",
    "season_prior_month_room_seg_mean",
    "season_prior_week_room_meal_mean",
    "season_prior_month_room_median",
    "season_prior_month_room_iqr",
    "season_prior_month_room_std",
)


def _season_key_arrays(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(frame)
    arrival = arrival_dates_from_features(frame)
    if arrival is not None and arrival.notna().all():
        months = arrival.dt.month.astype(str).to_numpy(dtype=object)
        weeks = arrival.dt.isocalendar().week.astype(int).astype(str).to_numpy(dtype=object)
    else:
        if "ArrivalDateMonth" in frame.columns:
            m_ser = frame["ArrivalDateMonth"]
            if pd.api.types.is_numeric_dtype(m_ser):
                months = (
                    pd.to_numeric(m_ser, errors="coerce")
                    .fillna(-1)
                    .astype(int)
                    .astype(str)
                    .to_numpy(dtype=object)
                )
            else:
                m_num = m_ser.astype("string").str.strip().str.title().map(_MONTH_NUMBERS)
                months = m_num.fillna(-1).astype(int).astype(str).to_numpy(dtype=object)
        else:
            months = np.full(n, "__MISSING__", dtype=object)
        if "ArrivalDateWeekNumber" in frame.columns:
            weeks = (
                pd.to_numeric(frame["ArrivalDateWeekNumber"], errors="coerce")
                .fillna(-1)
                .astype(int)
                .astype(str)
                .to_numpy(dtype=object)
            )
        else:
            weeks = np.full(n, "__MISSING__", dtype=object)

    rooms = (
        _normalize_te_keys(frame["ReservedRoomType"])
        if "ReservedRoomType" in frame.columns
        else np.full(n, "__MISSING__", dtype=object)
    )
    segs = (
        _normalize_te_keys(frame["MarketSegment"])
        if "MarketSegment" in frame.columns
        else np.full(n, "__MISSING__", dtype=object)
    )
    meals = (
        _normalize_te_keys(frame["Meal"])
        if "Meal" in frame.columns
        else np.full(n, "__MISSING__", dtype=object)
    )
    return months, weeks, rooms, segs, meals


def _fit_settled_prior_tables(
    months: np.ndarray,
    weeks: np.ndarray,
    rooms: np.ndarray,
    segs: np.ndarray,
    meals: np.ndarray,
    y: np.ndarray,
    *,
    m1: float = 20.0,
    m2: float = 25.0,
    m3: float = 30.0,
    m4: float = 30.0,
) -> dict[str, Any]:
    finite = np.isfinite(y)
    if not finite.any():
        return {
            "global_mean": 0.0,
            "global_median": 0.0,
            "global_iqr": 0.0,
            "global_std": 0.0,
            "l1_mean": {},
            "l2_mean": {},
            "l2_median": {},
            "l2_iqr": {},
            "l2_std": {},
            "l3_mean": {},
            "l4_mean": {},
        }
    yv = y[finite]
    g_mean = float(np.mean(yv))
    g_median = float(np.median(yv))
    g_iqr = float(np.percentile(yv, 75) - np.percentile(yv, 25))
    g_std = float(np.std(yv))

    df = pd.DataFrame(
        {
            "m": months[finite],
            "w": weeks[finite],
            "r": rooms[finite],
            "s": segs[finite],
            "b": meals[finite],
            "y": yv,
        }
    )

    g1 = df.groupby("m", sort=False)["y"].agg(["count", "mean"])
    c1 = g1["count"].to_numpy(dtype="float64")
    v1 = (c1 * g1["mean"].to_numpy(dtype="float64") + m1 * g_mean) / np.maximum(c1 + m1, 1e-12)
    l1_mean = dict(zip(g1.index.tolist(), v1.tolist(), strict=True))

    g2 = df.groupby(["m", "r"], sort=False)["y"].agg(
        count="count",
        mean="mean",
        median="median",
        q25=lambda s: float(np.percentile(s, 25)),
        q75=lambda s: float(np.percentile(s, 75)),
        std=lambda s: float(np.std(s)) if len(s) >= 2 else g_std,
    )
    l2_mean: dict[tuple[Any, Any], float] = {}
    l2_median: dict[tuple[Any, Any], float] = {}
    l2_iqr: dict[tuple[Any, Any], float] = {}
    l2_std: dict[tuple[Any, Any], float] = {}
    for key, row in g2.iterrows():
        cnt = float(row["count"])
        parent_m = l1_mean.get(key[0], g_mean)
        l2_mean[key] = (cnt * float(row["mean"]) + m2 * parent_m) / max(cnt + m2, 1e-12)
        l2_median[key] = (cnt * float(row["median"]) + m2 * g_median) / max(cnt + m2, 1e-12)
        iqr_raw = float(row["q75"] - row["q25"]) if cnt >= 2 else g_iqr
        l2_iqr[key] = (cnt * iqr_raw + m2 * g_iqr) / max(cnt + m2, 1e-12)
        std_raw = float(row["std"]) if cnt >= 2 else g_std
        l2_std[key] = (cnt * std_raw + m2 * g_std) / max(cnt + m2, 1e-12)

    g3 = df.groupby(["m", "r", "s"], sort=False)["y"].agg(["count", "mean"])
    l3_mean: dict[tuple[Any, Any, Any], float] = {}
    for key, row in g3.iterrows():
        cnt = float(row["count"])
        parent = l2_mean.get((key[0], key[1]), l1_mean.get(key[0], g_mean))
        l3_mean[key] = (cnt * float(row["mean"]) + m3 * parent) / max(cnt + m3, 1e-12)

    g4 = df.groupby(["w", "r", "b"], sort=False).agg(
        count=("y", "count"),
        mean=("y", "mean"),
        m_mode=("m", "first"),
    )
    l4_mean: dict[tuple[Any, Any, Any], float] = {}
    for key, row in g4.iterrows():
        cnt = float(row["count"])
        m_ref = row["m_mode"]
        parent = l2_mean.get((m_ref, key[1]), l1_mean.get(m_ref, g_mean))
        l4_mean[key] = (cnt * float(row["mean"]) + m4 * parent) / max(cnt + m4, 1e-12)

    return {
        "global_mean": g_mean,
        "global_median": g_median,
        "global_iqr": g_iqr,
        "global_std": g_std,
        "l1_mean": l1_mean,
        "l2_mean": l2_mean,
        "l2_median": l2_median,
        "l2_iqr": l2_iqr,
        "l2_std": l2_std,
        "l3_mean": l3_mean,
        "l4_mean": l4_mean,
    }


def _apply_settled_prior_tables(
    tables: dict[str, Any],
    months: np.ndarray,
    weeks: np.ndarray,
    rooms: np.ndarray,
    segs: np.ndarray,
    meals: np.ndarray,
) -> dict[str, np.ndarray]:
    g_mean = tables["global_mean"]
    g_med = tables["global_median"]
    g_iqr = tables["global_iqr"]
    g_std = tables["global_std"]
    l1_m = tables["l1_mean"]
    l2_m = tables["l2_mean"]
    l2_md = tables["l2_median"]
    l2_iqr = tables["l2_iqr"]
    l2_std = tables["l2_std"]
    l3_m = tables["l3_mean"]
    l4_m = tables["l4_mean"]

    m_list = months.tolist()
    w_list = weeks.tolist()
    r_list = rooms.tolist()
    s_list = segs.tolist()
    b_list = meals.tolist()

    out_l1 = np.fromiter(
        (l1_m.get(m, g_mean) for m in m_list), dtype="float64", count=len(m_list)
    )
    mr_keys = list(zip(m_list, r_list, strict=True))
    out_l2 = np.fromiter(
        (l2_m.get(k, l1_m.get(k[0], g_mean)) for k in mr_keys),
        dtype="float64",
        count=len(mr_keys),
    )
    out_l2_med = np.fromiter(
        (l2_md.get(k, g_med) for k in mr_keys), dtype="float64", count=len(mr_keys)
    )
    out_l2_iqr = np.fromiter(
        (l2_iqr.get(k, g_iqr) for k in mr_keys), dtype="float64", count=len(mr_keys)
    )
    out_l2_std = np.fromiter(
        (l2_std.get(k, g_std) for k in mr_keys), dtype="float64", count=len(mr_keys)
    )
    mrs_keys = list(zip(m_list, r_list, s_list, strict=True))
    out_l3 = np.fromiter(
        (l3_m.get(k, l2_m.get((k[0], k[1]), l1_m.get(k[0], g_mean))) for k in mrs_keys),
        dtype="float64",
        count=len(mrs_keys),
    )
    wrb_keys = list(zip(w_list, r_list, b_list, strict=True))
    out_l4 = np.fromiter(
        (
            l4_m.get(k, l2_m.get((m_val, k[1]), l1_m.get(m_val, g_mean)))
            for k, m_val in zip(wrb_keys, m_list, strict=True)
        ),
        dtype="float64",
        count=len(wrb_keys),
    )
    return {
        "season_prior_month_mean": out_l1,
        "season_prior_month_room_mean": out_l2,
        "season_prior_month_room_seg_mean": out_l3,
        "season_prior_week_room_meal_mean": out_l4,
        "season_prior_month_room_median": out_l2_med,
        "season_prior_month_room_iqr": out_l2_iqr,
        "season_prior_month_room_std": out_l2_std,
    }


class SettledSeasonPriorTransformer(BaseEstimator, TransformerMixin):
    """Hierarchical Empirical-Bayes settled-checkout seasonal rate priors.

    Uses only settled rows in the training fold (with ``checkout_date <= query_booking_date``
    when cutoff filtering applies) computed strictly out-of-fold inside ``fit_transform``.
    """

    def __init__(
        self,
        smoothing_l1: float = 20.0,
        smoothing_l2: float = 25.0,
        smoothing_l3: float = 30.0,
        smoothing_l4: float = 30.0,
        n_splits: int = 5,
        random_state: int = 42,
        enabled: bool = True,
    ) -> None:
        self.smoothing_l1 = smoothing_l1
        self.smoothing_l2 = smoothing_l2
        self.smoothing_l3 = smoothing_l3
        self.smoothing_l4 = smoothing_l4
        self.n_splits = n_splits
        self.random_state = random_state
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Any = None) -> SettledSeasonPriorTransformer:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        if not self.enabled or y is None:
            self.has_target_ = False
            self.tables_: dict[str, Any] = _fit_settled_prior_tables(
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                np.empty(0, dtype="float64"),
            )
            return self

        yt = np.asarray(y, dtype="float64")
        chk = checkout_dates_from_features(frame)
        book = booking_dates_from_features(frame)
        settled_mask = np.ones(len(frame), dtype=bool)
        if chk is not None and book is not None and chk.notna().all() and book.notna().all():
            max_book = pd.Timestamp(book.max())
            settled_candidate = (chk <= max_book).to_numpy(dtype=bool)
            if settled_candidate.sum() >= 5:
                settled_mask = settled_candidate

        months, weeks, rooms, segs, meals = _season_key_arrays(frame)
        self.tables_ = _fit_settled_prior_tables(
            months[settled_mask],
            weeks[settled_mask],
            rooms[settled_mask],
            segs[settled_mask],
            meals[settled_mask],
            yt[settled_mask],
            m1=float(self.smoothing_l1),
            m2=float(self.smoothing_l2),
            m3=float(self.smoothing_l3),
            m4=float(self.smoothing_l4),
        )
        self.has_target_ = True
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        self.fit(X, y)
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled or not self.has_target_:
            return self.transform(frame)

        yt = np.asarray(y, dtype="float64")
        n_rows = len(frame)
        months, weeks, rooms, segs, meals = _season_key_arrays(frame)
        out = {col: np.zeros(n_rows, dtype="float64") for col in SETTLED_PRIOR_FEATURE_COLUMNS}

        groups = near_duplicate_groups(frame)
        n_unique = int(len(np.unique(groups))) if n_rows else 0
        if n_rows >= 2 and self.n_splits >= 2:
            if n_unique >= 2:
                k_splits = min(self.n_splits, n_unique)
                splits = GroupKFold(n_splits=k_splits).split(frame, yt, groups)
            else:
                k_splits = min(self.n_splits, n_rows)
                splits = KFold(
                    n_splits=k_splits, shuffle=True, random_state=self.random_state
                ).split(frame, yt)

            for tr_idx, va_idx in splits:
                fold_tables = _fit_settled_prior_tables(
                    months[tr_idx],
                    weeks[tr_idx],
                    rooms[tr_idx],
                    segs[tr_idx],
                    meals[tr_idx],
                    yt[tr_idx],
                    m1=float(self.smoothing_l1),
                    m2=float(self.smoothing_l2),
                    m3=float(self.smoothing_l3),
                    m4=float(self.smoothing_l4),
                )
                fold_vals = _apply_settled_prior_tables(
                    fold_tables,
                    months[va_idx],
                    weeks[va_idx],
                    rooms[va_idx],
                    segs[va_idx],
                    meals[va_idx],
                )
                for col in SETTLED_PRIOR_FEATURE_COLUMNS:
                    out[col][va_idx] = fold_vals[col]

        for col in SETTLED_PRIOR_FEATURE_COLUMNS:
            frame[col] = pd.Series(out[col], index=frame.index, dtype="float64")
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["tables_", "has_target_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.enabled:
            return frame
        months, weeks, rooms, segs, meals = _season_key_arrays(frame)
        vals = _apply_settled_prior_tables(self.tables_, months, weeks, rooms, segs, meals)
        for col in SETTLED_PRIOR_FEATURE_COLUMNS:
            frame[col] = pd.Series(vals[col], index=frame.index, dtype="float64")
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            cols = [c for c in input_features]
        elif hasattr(self, "feature_names_in_"):
            cols = list(self.feature_names_in_)
        else:
            cols = []
        if not self.enabled:
            return np.asarray(cols, dtype=object)
        return np.asarray(
            cols + [c for c in SETTLED_PRIOR_FEATURE_COLUMNS if c not in cols],
            dtype=object,
        )


def compute_recency_weights(
    frame: pd.DataFrame,
    half_life_days: float | None,
) -> np.ndarray | None:
    """Compute exponential recency weights strictly from training *frame* checkout/booking dates."""
    if half_life_days is None or float(half_life_days) <= 0.0:
        return None
    if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
        return None
    chk = checkout_dates_from_features(frame)
    if chk is None or not chk.notna().all():
        chk = booking_dates_from_features(frame)
    if chk is None or not chk.notna().all():
        return None
    ref = pd.Timestamp(chk.max()) + pd.Timedelta(days=1)
    age_days = np.clip((ref - chk).dt.days.to_numpy(dtype="float64"), 0.0, None)
    weights = np.power(0.5, age_days / float(half_life_days))
    mean_w = float(np.mean(weights))
    if not np.isfinite(mean_w) or mean_w <= 0.0:
        return None
    return weights / mean_w
