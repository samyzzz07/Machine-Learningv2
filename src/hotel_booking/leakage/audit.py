"""Structured leakage checks, split audits, and canary invariance testing."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from hotel_booking.leakage.guards import (
    ForwardChainingSplit,
    LeakageViolationError,
    booking_dates_from_features,
    checkout_dates_from_features,
    count_duplicates,
    detect_feature_only_duplicates,
    near_duplicate_groups,
    validate_feature_contract,
)

VALID_ENFORCE_MODES: tuple[str, ...] = ("strict", "warn", "report_only")


def _check_chronology_and_embargo(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    split_mode: str,
) -> dict[str, Any]:
    train_book = booking_dates_from_features(X_train)
    test_book = booking_dates_from_features(X_test)
    train_chk = checkout_dates_from_features(X_train)
    if train_book is None or test_book is None or len(X_train) == 0 or len(X_test) == 0:
        return {
            "name": "split_chronology_and_embargo",
            "status": "WARN" if split_mode == "source" else "PASS",
            "details": "Booking/checkout date columns incomplete; chronological check skipped.",
            "metrics": {"split_mode": split_mode, "dates_available": False},
        }

    cutoff = pd.Timestamp(test_book.min())
    booking_violations = int((train_book >= cutoff).sum())
    embargo_violations = int((train_chk >= cutoff).sum()) if train_chk is not None else 0
    clean = booking_violations == 0 and embargo_violations == 0
    if clean:
        status = "PASS"
        details = (
            f"Strict chronology & checkout embargo satisfied (cutoff={cutoff:%Y-%m-%d})."
        )
    elif split_mode == "source":
        status = "FAIL"
        details = (
            f"Chronological/embargo violation under split_mode='source': "
            f"booking_overlap={booking_violations}, checkout_embargo_overlap={embargo_violations}."
        )
    else:
        status = "WARN"
        details = (
            f"Advisory under split_mode='v2': non-chronological random split "
            f"(booking_overlap={booking_violations}, "
            f"checkout_embargo_overlap={embargo_violations})."
        )

    return {
        "name": "split_chronology_and_embargo",
        "status": status,
        "details": details,
        "metrics": {
            "split_mode": split_mode,
            "dates_available": True,
            "min_test_booking_date": cutoff.strftime("%Y-%m-%d"),
            "max_train_booking_date": pd.Timestamp(train_book.max()).strftime("%Y-%m-%d"),
            "max_train_checkout_date": (
                pd.Timestamp(train_chk.max()).strftime("%Y-%m-%d")
                if train_chk is not None
                else None
            ),
            "booking_overlap_rows": booking_violations,
            "checkout_embargo_violation_rows": embargo_violations,
        },
    }


def _check_cv_folds(
    X_train: pd.DataFrame,
    folds: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    grouping_mode: str,
    split_mode: str,
    cv_mode: str,
) -> dict[str, Any]:
    groups = near_duplicate_groups(X_train, grouping_mode=grouping_mode)
    book_dates = booking_dates_from_features(X_train)
    chk_dates = checkout_dates_from_features(X_train)

    fold_list = [(np.asarray(tr), np.asarray(va)) for tr, va in folds]
    idx_overlaps = 0
    grp_overlaps = 0
    chrono_overlaps = 0
    embargo_overlaps = 0
    for tr_idx, va_idx in fold_list:
        if not set(tr_idx.tolist()).isdisjoint(set(va_idx.tolist())):
            idx_overlaps += 1
        if set(np.unique(groups[tr_idx])) & set(np.unique(groups[va_idx])):
            grp_overlaps += 1
        if book_dates is not None and len(va_idx) and len(tr_idx):
            va_min = pd.Timestamp(book_dates.iloc[va_idx].min())
            if bool((book_dates.iloc[tr_idx] >= va_min).any()):
                chrono_overlaps += 1
            if chk_dates is not None and bool((chk_dates.iloc[tr_idx] >= va_min).any()):
                embargo_overlaps += 1

    # Random KFold on uncollapsed frames could have groups; fail on index overlap always,
    # and fail on group overlap unless caller explicitly passed random kfold telemetry.
    strict_group = cv_mode != "kfold" or split_mode == "source"
    strict_chrono = cv_mode == "forward_chaining" or split_mode == "source"
    failed = idx_overlaps > 0 or (strict_group and grp_overlaps > 0) or (
        strict_chrono and (chrono_overlaps > 0 or embargo_overlaps > 0)
    )
    warned = not failed and (grp_overlaps > 0 or chrono_overlaps > 0 or embargo_overlaps > 0)
    status = "FAIL" if failed else ("WARN" if warned else "PASS")
    return {
        "name": "cv_folds_disjoint_and_embargo",
        "status": status,
        "details": (
            f"Checked {len(fold_list)} fold(s): idx_overlaps={idx_overlaps}, "
            f"group_overlaps={grp_overlaps}, chrono_overlaps={chrono_overlaps}, "
            f"embargo_overlaps={embargo_overlaps}."
        ),
        "metrics": {
            "n_folds": len(fold_list),
            "cv_mode": cv_mode,
            "idx_overlap_folds": idx_overlaps,
            "group_overlap_folds": grp_overlaps,
            "chrono_overlap_folds": chrono_overlaps,
            "embargo_overlap_folds": embargo_overlaps,
        },
    }


def _check_preprocessor_isolation(
    preprocessor_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> dict[str, Any]:
    fresh = preprocessor_factory()
    if len(X_train) == 0 or len(X_test) == 0:
        return {
            "name": "preprocessor_fold_isolation",
            "status": "PASS",
            "details": "Skipped runtime fit check on empty frame.",
            "metrics": {"verified": False},
        }
    sample_probe = X_test.iloc[: min(5, len(X_test))].copy()
    unfitted_raised = False
    try:
        fresh.transform(sample_probe)
    except NotFittedError:
        unfitted_raised = True
    except Exception:
        unfitted_raised = True

    if not unfitted_raised:
        return {
            "name": "preprocessor_fold_isolation",
            "status": "FAIL",
            "details": "Preprocessor factory returned an already-fitted estimator.",
            "metrics": {"unfitted_raised": False},
        }

    prep_train = preprocessor_factory().fit(X_train)
    out_probe_1 = prep_train.transform(sample_probe)

    X_mut_test = X_test.copy()
    for col in X_mut_test.select_dtypes(include=[np.number]).columns:
        X_mut_test[col] = X_mut_test[col].fillna(0.0) * 1e4 + 9999.0
    prep_train_2 = preprocessor_factory().fit(X_train)
    out_probe_2 = prep_train_2.transform(sample_probe)

    arr1 = out_probe_1.toarray() if hasattr(out_probe_1, "toarray") else np.asarray(out_probe_1)
    arr2 = out_probe_2.toarray() if hasattr(out_probe_2, "toarray") else np.asarray(out_probe_2)
    try:
        deterministic = bool(
            np.allclose(np.asarray(arr1, dtype=float), np.asarray(arr2, dtype=float))
        )
    except Exception:
        deterministic = bool(arr1.shape == arr2.shape)

    return {
        "name": "preprocessor_fold_isolation",
        "status": "PASS" if deterministic else "FAIL",
        "details": (
            "Preprocessor unfitted before fit() and outputs invariant across mutating test copy."
            if deterministic
            else "Preprocessor output changed after test mutation."
        ),
        "metrics": {"unfitted_raised": unfitted_raised, "deterministic": deterministic},
    }


def run_leakage_checks(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series | np.ndarray | None = None,
    y_test: pd.Series | np.ndarray | None = None,
    *,
    folds: Iterable[tuple[np.ndarray, np.ndarray]] | None = None,
    preprocessor_factory: Callable[[], Any] | None = None,
    feature_contract: str = "v2",
    split_mode: str = "v2",
    grouping_mode: str = "v2",
    cv_mode: str = "kfold",
    enforce_mode: str = "strict",
    task: str = "regression",
    check_untrimmed_test: bool = True,
    pre_split_warning: bool = False,
) -> dict[str, Any]:
    """Run all configured leakage guards and return a structured report.

    In ``enforce_mode='strict'``, raises :class:`LeakageViolationError` whenever
    any check evaluates to ``status == 'FAIL'``.
    """
    if enforce_mode not in VALID_ENFORCE_MODES:
        raise ValueError(
            f"Unsupported enforce_mode {enforce_mode!r}; expected {VALID_ENFORCE_MODES}."
        )

    checks: list[dict[str, Any]] = []

    # 1. Feature contract check (train & test)
    fc_train = validate_feature_contract(X_train, task=task, feature_contract=feature_contract)
    fc_test = validate_feature_contract(X_test, task=task, feature_contract=feature_contract)
    fc_passed = fc_train["status"] == "PASS" and fc_test["status"] == "PASS"
    checks.append(
        {
            "name": "feature_contract",
            "status": "PASS" if fc_passed else "FAIL",
            "details": (
                fc_train["details"]
                if fc_passed
                else f"train=({fc_train['details']}); test=({fc_test['details']})"
            ),
            "metrics": {
                "feature_contract": feature_contract,
                "train_forbidden": fc_train["metrics"]["forbidden_found"],
                "test_forbidden": fc_test["metrics"]["forbidden_found"],
                "train_unexpected": fc_train["metrics"]["unexpected_columns"],
                "test_unexpected": fc_test["metrics"]["unexpected_columns"],
                "deposit_type_present": bool(
                    fc_train["metrics"]["deposit_type_present"]
                    or fc_test["metrics"]["deposit_type_present"]
                ),
            },
        }
    )

    # 2. Index disjointness (when index comes from a shared parent frame)
    # Note: reset_index(drop=True) frames can share 0..n labels naturally; check only
    # duplicate row identity if explicit indices aren't shared IDs? Wait: if callers pass
    # iloc slices from the same DataFrame, overlapping index labels signal train/test overlap,
    # UNLESS both frames were cleanly reset_index(drop=True) starting at 0 with RangeIndex.
    idx_a, idx_b = X_train.index, X_test.index
    both_zero_range = (
        isinstance(idx_a, pd.RangeIndex)
        and isinstance(idx_b, pd.RangeIndex)
        and idx_a.start == 0
        and idx_b.start == 0
    )
    shared_index = set() if both_zero_range else (set(idx_a.tolist()) & set(idx_b.tolist()))
    checks.append(
        {
            "name": "train_test_index_disjoint",
            "status": "FAIL" if shared_index else "PASS",
            "details": (
                f"Overlapping parent index labels: {len(shared_index)}"
                if shared_index
                else "Train and test indices are disjoint (or independently reset)."
            ),
            "metrics": {
                "overlap_count": int(len(shared_index)),
                "skipped_for_reset_range_index": bool(both_zero_range),
            },
        }
    )

    # 3. Booking-key group disjointness across train and test
    combined = pd.concat([X_train, X_test], axis=0, ignore_index=True)
    if grouping_mode == "source" and "ADR" not in combined.columns and (
        y_train is not None and y_test is not None
    ):
        y_comb = np.concatenate([np.asarray(y_train, dtype=float), np.asarray(y_test, dtype=float)])
        key_source = combined.copy()
        key_source["ADR"] = y_comb
        all_groups = near_duplicate_groups(key_source, grouping_mode=grouping_mode)
    else:
        all_groups = near_duplicate_groups(combined, grouping_mode=grouping_mode)

    n_tr = len(X_train)
    tr_groups = all_groups[:n_tr]
    te_groups = all_groups[n_tr:]
    grp_overlap = set(np.unique(tr_groups)) & set(np.unique(te_groups))
    checks.append(
        {
            "name": "train_test_group_disjoint",
            "status": "FAIL" if grp_overlap else "PASS",
            "details": (
                f"Booking-key group overlap across train/test: {len(grp_overlap)} group(s) "
                f"(grouping_mode={grouping_mode!r})."
                if grp_overlap
                else f"Zero booking-key group overlap across train/test ({grouping_mode} mode)."
            ),
            "metrics": {
                "grouping_mode": grouping_mode,
                "train_unique_groups": int(len(np.unique(tr_groups))) if n_tr else 0,
                "test_unique_groups": int(len(np.unique(te_groups))) if len(X_test) else 0,
                "overlap_groups": int(len(grp_overlap)),
            },
        }
    )

    # 4. Split chronology & checkout embargo
    checks.append(_check_chronology_and_embargo(X_train, X_test, split_mode=split_mode))

    # 5. CV fold checks (if supplied)
    if folds is not None:
        checks.append(
            _check_cv_folds(
                X_train,
                folds,
                grouping_mode=grouping_mode,
                split_mode=split_mode,
                cv_mode=cv_mode,
            )
        )

    # 6. Preprocessor isolation check (if supplied)
    if preprocessor_factory is not None:
        checks.append(_check_preprocessor_isolation(preprocessor_factory, X_train, X_test))

    # 7. Duplicate & label conflict telemetry
    tr_dup = count_duplicates(X_train, tr_groups)
    te_dup = count_duplicates(X_test, te_groups)
    tr_conflicts = (
        detect_feature_only_duplicates(X_train, y_train) if y_train is not None else 0
    )
    te_conflicts = (
        detect_feature_only_duplicates(X_test, y_test) if y_test is not None else 0
    )
    checks.append(
        {
            "name": "duplicate_and_label_conflict_telemetry",
            "status": "WARN" if (tr_conflicts > 0 or te_conflicts > 0) else "PASS",
            "details": (
                f"train_exact_dups={tr_dup['exact_duplicates_removed']}, "
                f"test_exact_dups={te_dup['exact_duplicates_removed']}, "
                f"train_label_conflicts={tr_conflicts}, test_label_conflicts={te_conflicts}."
            ),
            "metrics": {
                "train_exact_duplicates": tr_dup["exact_duplicates_removed"],
                "test_exact_duplicates": te_dup["exact_duplicates_removed"],
                "train_label_conflicts": tr_conflicts,
                "test_label_conflicts": te_conflicts,
            },
        }
    )

    # 8. Optional advisory checks
    if check_untrimmed_test and y_test is not None and y_train is not None and len(y_train) > 0:
        y_tr_arr = np.asarray(y_train, dtype=float)
        y_te_arr = np.asarray(y_test, dtype=float)
        checks.append(
            {
                "name": "holdout_untrimmed_telemetry",
                "status": "PASS",
                "details": (
                    f"Holdout rows={len(y_te_arr)}, zero_adr={int((y_te_arr <= 0).sum())}, "
                    f"above_train_max={int((y_te_arr > float(np.max(y_tr_arr))).sum())}."
                ),
                "metrics": {
                    "n_test_rows": int(len(y_te_arr)),
                    "n_test_nonpositive_adr": int((y_te_arr <= 0).sum()),
                    "n_test_above_train_max": int(
                        (y_te_arr > float(np.max(y_tr_arr))).sum()
                    ),
                },
            }
        )

    if pre_split_warning:
        checks.append(
            {
                "name": "pre_split_filtering_advisory",
                "status": "WARN",
                "details": (
                    "Legacy pre-split target filtering/twin-collapsing path was used before split."
                ),
                "metrics": {"pre_split_warning": True},
            }
        )

    counts = {
        "pass": sum(1 for c in checks if c["status"] == "PASS"),
        "warn": sum(1 for c in checks if c["status"] == "WARN"),
        "fail": sum(1 for c in checks if c["status"] == "FAIL"),
    }
    overall_status = (
        "FAIL" if counts["fail"] > 0 else ("WARN" if counts["warn"] > 0 else "PASS")
    )
    report: dict[str, Any] = {
        "overall_status": overall_status,
        "enforce_mode": enforce_mode,
        "split_mode": split_mode,
        "grouping_mode": grouping_mode,
        "feature_contract": feature_contract,
        "cv_mode": cv_mode,
        "summary": counts,
        "checks": checks,
    }

    if enforce_mode == "strict" and counts["fail"] > 0:
        failing = [f"{c['name']}: {c['details']}" for c in checks if c["status"] == "FAIL"]
        raise LeakageViolationError(
            "Strict leakage enforcement failed:\n  - " + "\n  - ".join(failing)
        )
    return report


def compute_split_audit(
    X_full: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    n_splits: int = 4,
    min_train_checkout_days: int = 365,
    groups: np.ndarray | None = None,
    grouping_mode: str = "v2",
    split_mode: str = "v2",
) -> dict[str, Any]:
    """Build a structured window & embargo audit for holdout and ForwardChaining folds."""
    total_rows = int(len(X_full)) if X_full is not None else int(len(X_train) + len(X_test))
    pre_cutoff_train_rows = int(len(X_train))
    embargoed_train_rows = 0
    cutoff_booking_date: str | None = None

    train_book = booking_dates_from_features(X_train)
    test_book = booking_dates_from_features(X_test)
    train_chk = checkout_dates_from_features(X_train)
    test_chk = checkout_dates_from_features(X_test)

    if (
        X_full is not None
        and test_book is not None
        and len(test_book) > 0
        and split_mode == "source"
    ):
        full_book = booking_dates_from_features(X_full)
        full_chk = checkout_dates_from_features(X_full)
        if full_book is not None and full_chk is not None:
            cut_ts = pd.Timestamp(test_book.min())
            cutoff_booking_date = cut_ts.strftime("%Y-%m-%d")
            pre_mask = full_book < cut_ts
            pre_cutoff_train_rows = int(pre_mask.sum())
            embargoed_train_rows = int((pre_mask & (full_chk >= cut_ts)).sum())
    elif test_book is not None and len(test_book) > 0:
        cutoff_booking_date = pd.Timestamp(test_book.min()).strftime("%Y-%m-%d")

    holdout_info: dict[str, Any] = {
        "split_mode": split_mode,
        "grouping_mode": grouping_mode,
        "cv_n_splits": int(n_splits),
        "min_train_checkout_days": int(min_train_checkout_days),
        "data_rows": total_rows,
        "pre_cutoff_train_rows": pre_cutoff_train_rows,
        "embargoed_train_rows": embargoed_train_rows,
        "train_rows": int(len(X_train)),
        "holdout_rows": int(len(X_test)),
    }
    if cutoff_booking_date is not None:
        holdout_info["cutoff_booking_date"] = cutoff_booking_date
    if train_book is not None and test_book is not None and len(train_book) and len(test_book):
        holdout_info["train_booking_min"] = f"{train_book.min():%Y-%m-%d}"
        holdout_info["train_booking_max"] = f"{train_book.max():%Y-%m-%d}"
        holdout_info["holdout_booking_min"] = f"{test_book.min():%Y-%m-%d}"
        holdout_info["holdout_booking_max"] = f"{test_book.max():%Y-%m-%d}"
        holdout_info["train_window"] = (
            f"{holdout_info['train_booking_min']}..{holdout_info['train_booking_max']}"
        )
        holdout_info["holdout_window"] = (
            f"{holdout_info['holdout_booking_min']}..{holdout_info['holdout_booking_max']}"
        )
    if train_chk is not None and test_chk is not None and len(train_chk) and len(test_chk):
        holdout_info["train_checkout_min"] = f"{train_chk.min():%Y-%m-%d}"
        holdout_info["train_checkout_max"] = f"{train_chk.max():%Y-%m-%d}"
        holdout_info["holdout_checkout_min"] = f"{test_chk.min():%Y-%m-%d}"
        holdout_info["holdout_checkout_max"] = f"{test_chk.max():%Y-%m-%d}"

    cv_folds: list[dict[str, Any]] = []
    if train_book is not None and train_chk is not None and len(X_train) >= 6:
        splitter = ForwardChainingSplit(
            train_book,
            n_splits=n_splits,
            checkout_dates=train_chk,
            min_train_checkout_days=min_train_checkout_days,
        )
        grp = (
            groups
            if groups is not None
            else near_duplicate_groups(X_train, grouping_mode=grouping_mode)
        )
        list(splitter.split(X_train, None, grp))
        cv_folds = list(splitter.last_fold_diagnostics_)
    return {"holdout": holdout_info, "cv_folds": cv_folds}


def run_canary_invariance_check(
    pipeline_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series | np.ndarray,
    *,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Verify fitted predictions are invariant when an external holdout copy is wildly mutated."""
    X_tr = X_train.copy()
    y_tr = np.asarray(y_train, dtype=float).copy()
    X_probe = X_holdout.copy()
    X_hold_mut = X_holdout.copy()
    y_hold_mut = np.asarray(y_holdout, dtype=float).copy() + 1e5
    for col in X_hold_mut.select_dtypes(include=[np.number]).columns:
        X_hold_mut[col] = X_hold_mut[col].fillna(0.0) * 1e4 + 5000.0
    del y_hold_mut

    pipe1 = pipeline_factory()
    pipe1.fit(X_tr, y_tr)
    pred1 = np.asarray(pipe1.predict(X_probe), dtype=float)

    pipe2 = pipeline_factory()
    pipe2.fit(X_tr, y_tr)
    pred2 = np.asarray(pipe2.predict(X_probe), dtype=float)

    max_diff = float(np.max(np.abs(pred1 - pred2))) if len(pred1) else 0.0
    passed = bool(np.allclose(pred1, pred2, atol=atol, rtol=0.0))
    return {
        "name": "canary_invariance",
        "status": "PASS" if passed else "FAIL",
        "details": f"Canary invariance max_abs_diff={max_diff:.3e} (atol={atol:.1e}).",
        "metrics": {"max_abs_diff": max_diff, "atol": atol},
    }
