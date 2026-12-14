"""Leakage and split-audit report writers (JSON, CSV, Markdown)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_leakage_report(
    report: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write ``leakage_report.json``, ``leakage_checks.csv``, and ``leakage_report.md``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "leakage_report.json"
    csv_path = out_dir / "leakage_checks.csv"
    md_path = out_dir / "leakage_report.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    rows = [
        {
            "check": c["name"],
            "status": c["status"],
            "details": c["details"],
            "metrics_json": json.dumps(c.get("metrics") or {}, sort_keys=True),
        }
        for c in report.get("checks") or []
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    summary = report.get("summary") or {}
    lines = [
        "# Leakage Enforcement Report",
        "",
        f"- **Overall status:** `{report.get('overall_status', 'UNKNOWN')}`",
        f"- **Enforce mode:** `{report.get('enforce_mode', 'strict')}`",
        f"- **Split mode:** `{report.get('split_mode', 'v2')}`",
        f"- **Grouping mode:** `{report.get('grouping_mode', 'v2')}`",
        f"- **Feature contract:** `{report.get('feature_contract', 'v2')}`",
        f"- **CV mode:** `{report.get('cv_mode', 'kfold')}`",
        f"- **Counts:** PASS={summary.get('pass', 0)} | "
        f"WARN={summary.get('warn', 0)} | FAIL={summary.get('fail', 0)}",
        "",
        "| Check | Status | Details |",
        "|---|---|---|",
    ]
    for c in report.get("checks") or []:
        safe_details = str(c["details"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{c['name']}` | **{c['status']}** | {safe_details} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}


def write_split_audit_reports(
    audit: dict[str, Any],
    report_dir: str | Path,
) -> dict[str, Path]:
    """Write ``regression_split_audit.json`` and ``regression_split_audit.csv``."""
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "regression_split_audit.json"
    csv_path = out_dir / "regression_split_audit.csv"
    json_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    holdout = audit.get("holdout") or {}
    h_chk_span: int | None = None
    if holdout.get("train_checkout_min") and holdout.get("train_checkout_max"):
        h_chk_span = int(
            (
                pd.Timestamp(holdout["train_checkout_max"])
                - pd.Timestamp(holdout["train_checkout_min"])
            ).days
        )
    rows: list[dict[str, Any]] = [
        {
            "partition": "holdout",
            "cutoff_booking_date": holdout.get("cutoff_booking_date"),
            "pre_embargo_train_rows": holdout.get("pre_cutoff_train_rows"),
            "embargoed_train_rows": holdout.get("embargoed_train_rows"),
            "train_rows": holdout.get("train_rows"),
            "val_or_holdout_rows": holdout.get("holdout_rows"),
            "train_booking_min": holdout.get("train_booking_min"),
            "train_booking_max": holdout.get("train_booking_max"),
            "train_checkout_min": holdout.get("train_checkout_min"),
            "train_checkout_max": holdout.get("train_checkout_max"),
            "train_checkout_span_days": h_chk_span,
            "min_train_checkout_days": holdout.get("min_train_checkout_days"),
            "burn_in_applied": None,
            "val_booking_min": holdout.get("holdout_booking_min"),
            "val_booking_max": holdout.get("holdout_booking_max"),
            "val_checkout_min": holdout.get("holdout_checkout_min"),
            "val_checkout_max": holdout.get("holdout_checkout_max"),
        }
    ]
    for fold_info in audit.get("cv_folds") or []:
        rows.append(
            {
                "partition": f"cv_fold_{fold_info['fold']}",
                "cutoff_booking_date": fold_info.get("cutoff_booking_date"),
                "pre_embargo_train_rows": fold_info.get("pre_embargo_train_rows"),
                "embargoed_train_rows": fold_info.get("embargoed_train_rows"),
                "train_rows": fold_info.get("train_rows"),
                "val_or_holdout_rows": fold_info.get("val_rows"),
                "train_booking_min": fold_info.get("train_booking_min"),
                "train_booking_max": fold_info.get("train_booking_max"),
                "train_checkout_min": fold_info.get("train_checkout_min"),
                "train_checkout_max": fold_info.get("train_checkout_max"),
                "train_checkout_span_days": fold_info.get("train_checkout_span_days"),
                "min_train_checkout_days": fold_info.get("min_train_checkout_days"),
                "burn_in_applied": fold_info.get("burn_in_applied"),
                "val_booking_min": fold_info.get("val_booking_min"),
                "val_booking_max": fold_info.get("val_booking_max"),
                "val_checkout_min": fold_info.get("val_checkout_min"),
                "val_checkout_max": fold_info.get("val_checkout_max"),
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return {"json": json_path, "csv": csv_path}
