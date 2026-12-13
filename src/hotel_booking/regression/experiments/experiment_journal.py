"""Immutable experiment journal and structured registry for ADR regression.

Maintains four synchronized, append-only artifacts under ``docs/regression_journal/``:
1. ``experiments/<EXP-ID>.json`` — canonical complete experiment snapshot (never overwritten).
2. ``experiment_registry.jsonl`` — append-only JSONL registry (one record per experiment).
3. ``experiment_registry.csv`` — flat CSV registry (one row per ``(experiment_id, model)``).
4. ``experiment_journal.md`` — chronological human-readable Markdown journal.

This module uses Python's standard library only and stays decoupled from model
training, preprocessing, and plotting logic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_JOURNAL_DIR = REPO_ROOT / "docs" / "regression_journal"
DEFAULT_RESULTS_DIR = REPO_ROOT / "outputs" / "results" / "regression"

EXPERIMENTS_SUBDIR = "experiments"
JSONL_FILENAME = "experiment_registry.jsonl"
CSV_FILENAME = "experiment_registry.csv"
MD_FILENAME = "experiment_journal.md"

VALID_STATUSES = ("reference", "completed", "accepted", "rejected", "failed")
VALID_STAGES = (
    "data_cleaning",
    "preprocessing",
    "baseline_comparison",
    "model_comparison",
    "hyperparameter_tuning",
    "final_test_evaluation",
)
VALID_PROVENANCES = ("recovered_from_artifacts", "recorded_automatically")

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")

_REQUIRED_MODEL_METRICS = (
    "cv_rmse_mean",
    "cv_rmse_std",
    "cv_mae_mean",
    "cv_mae_std",
    "cv_r2_mean",
    "cv_r2_std",
    "fit_time_mean_s",
    "total_cv_time_s",
)
_OPTIONAL_FOLD_LISTS = (
    "fold_rmse",
    "fold_mae",
    "fold_r2",
    "fold_fit_time_s",
)
_TEST_METRIC_KEYS = ("test_rmse", "test_mae", "test_r2")

CSV_COLUMNS = (
    "experiment_id",
    "timestamp",
    "recorded_at",
    "provenance",
    "stage",
    "status",
    "decision",
    "model",
    "cv_rmse_mean",
    "cv_rmse_std",
    "cv_mae_mean",
    "cv_mae_std",
    "cv_r2_mean",
    "cv_r2_std",
    "fit_time_mean_s",
    "total_cv_time_s",
    "test_set_evaluated",
    "preprocessing_version",
    "git_commit",
    "git_dirty",
    "error_type",
    "snapshot_path",
)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_repo_relative(path: Path | str) -> str:
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return candidate.as_posix()


def _run_git(args: list[str], cwd: Path = REPO_ROOT) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def capture_reproducibility_context(
    *,
    dataset_path: Path | None = None,
    split_path: Path | None = None,
    include_environment: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Capture Git revision, dataset/split hashes, and optional runtime environment."""
    git_commit = _run_git(["rev-parse", "HEAD"], cwd=repo_root)
    git_short = _run_git(["rev-parse", "--short", "HEAD"], cwd=repo_root)
    git_branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    git_porcelain = _run_git(["status", "--porcelain"], cwd=repo_root)
    git_dirty = None if git_porcelain is None else bool(git_porcelain)

    dataset_sha256 = (
        _file_sha256(dataset_path) if dataset_path and dataset_path.is_file() else None
    )
    split_sha256 = _file_sha256(split_path) if split_path and split_path.is_file() else None

    package_versions: dict[str, str | None] | None = None
    python_version: str | None = None
    platform_info: str | None = None
    if include_environment:
        python_version = sys.version.split()[0]
        platform_info = platform.platform()
        package_versions = {}
        for pkg in ("scikit-learn", "numpy", "pandas", "scipy", "matplotlib"):
            try:
                package_versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                package_versions[pkg] = None

    return {
        "git_commit": git_commit,
        "git_commit_short": git_short,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "dataset_path": _to_repo_relative(dataset_path) if dataset_path is not None else None,
        "dataset_sha256": dataset_sha256,
        "split_path": _to_repo_relative(split_path) if split_path is not None else None,
        "split_sha256": split_sha256,
        "python_version": python_version,
        "platform": platform_info,
        "package_versions": package_versions,
    }


def validate_experiment_record(record: dict[str, Any]) -> None:
    """Validate experiment schema, metric finiteness, status semantics, and test guardrail."""
    if not isinstance(record, dict):
        raise ValueError("Experiment record must be a dict.")

    exp_id = record.get("experiment_id")
    if not isinstance(exp_id, str) or not _ID_PATTERN.match(exp_id):
        raise ValueError(
            f"Invalid experiment_id {exp_id!r}; expected 2-64 alphanumeric/._- characters."
        )

    status = record.get("status")
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {VALID_STATUSES}.")

    stage = record.get("stage")
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage {stage!r}; expected one of {VALID_STAGES}.")

    provenance = record.get("provenance")
    if provenance not in VALID_PROVENANCES:
        raise ValueError(
            f"Invalid provenance {provenance!r}; expected one of {VALID_PROVENANCES}."
        )

    for text_field in ("timestamp", "hypothesis", "decision", "reasoning"):
        val = record.get(text_field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Field '{text_field}' must be a non-empty string.")

    cv_protocol = record.get("cv_protocol")
    if not isinstance(cv_protocol, dict):
        raise ValueError("Field 'cv_protocol' must be a dict.")
    test_evaluated = bool(cv_protocol.get("test_set_evaluated", False))
    if test_evaluated and stage != "final_test_evaluation":
        raise ValueError(
            "Test-set guardrail violated: test_set_evaluated=True is only allowed "
            "when stage='final_test_evaluation'."
        )

    models = record.get("models", [])
    if not isinstance(models, list):
        raise ValueError("Field 'models' must be a list.")

    error = record.get("error")
    if status == "failed":
        if not isinstance(error, dict) or not str(error.get("error_type", "")).strip():
            raise ValueError("Failed experiments must provide error={'error_type', 'message'}.")
        if not str(error.get("message", "")).strip():
            raise ValueError("Failed experiments must provide a non-empty error['message'].")
        for model_entry in models:
            _validate_model_entry(
                model_entry,
                require_metrics=False,
                allow_test_metrics=test_evaluated,
            )
    else:
        if error is not None:
            raise ValueError(f"Non-failed experiment (status={status!r}) must have error=None.")
        if stage != "data_cleaning" and not models:
            raise ValueError(
                f"Experiment with status={status!r} and stage={stage!r} must include models."
            )
        for model_entry in models:
            _validate_model_entry(
                model_entry,
                require_metrics=(stage != "data_cleaning"),
                allow_test_metrics=test_evaluated,
            )


def _validate_model_entry(
    entry: dict[str, Any],
    *,
    require_metrics: bool,
    allow_test_metrics: bool,
) -> None:
    if not isinstance(entry, dict):
        raise ValueError("Each item in 'models' must be a dict.")
    model_name = entry.get("model")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Each model entry must include a non-empty 'model' name.")

    for key in _TEST_METRIC_KEYS:
        if entry.get(key) is not None:
            if not allow_test_metrics:
                raise ValueError(
                    f"Test-set guardrail violated: model '{model_name}' contains '{key}' "
                    "outside stage='final_test_evaluation'."
                )
            if not _is_finite_number(entry[key]):
                raise ValueError(f"Model '{model_name}' metric '{key}' must be finite.")

    for key in _REQUIRED_MODEL_METRICS:
        value = entry.get(key)
        if value is None:
            if require_metrics:
                raise ValueError(
                    f"Model '{model_name}' is missing required metric '{key}'."
                )
            continue
        if not _is_finite_number(value):
            raise ValueError(
                f"Model '{model_name}' metric '{key}' must be a finite number, got {value!r}."
            )

    for fold_key in _OPTIONAL_FOLD_LISTS:
        values = entry.get(fold_key)
        if values is None:
            continue
        if not isinstance(values, list) or not values:
            raise ValueError(f"Model '{model_name}' field '{fold_key}' must be a non-empty list.")
        for item in values:
            if not _is_finite_number(item):
                raise ValueError(
                    f"Model '{model_name}' fold metric '{fold_key}' contains non-finite {item!r}."
                )


def list_registered_ids(journal_dir: Path = DEFAULT_JOURNAL_DIR) -> set[str]:
    """Collect all experiment IDs already recorded in snapshots, JSONL, or CSV."""
    journal_dir = Path(journal_dir)
    ids: set[str] = set()

    experiments_dir = journal_dir / EXPERIMENTS_SUBDIR
    if experiments_dir.is_dir():
        for path in experiments_dir.glob("*.json"):
            ids.add(path.stem)

    jsonl_path = journal_dir / JSONL_FILENAME
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if "experiment_id" in item:
                ids.add(str(item["experiment_id"]))

    csv_path = journal_dir / CSV_FILENAME
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("experiment_id"):
                    ids.add(row["experiment_id"])

    return ids


def _format_num(value: Any, decimals: int = 4) -> str:
    if value is None:
        return ""
    return f"{float(value):.{decimals}f}"


def _build_csv_rows(record: dict[str, Any], snapshot_rel: str) -> list[dict[str, str]]:
    prep = record.get("preprocessing_settings") or {}
    repro = record.get("reproducibility") or {}
    cv_protocol = record.get("cv_protocol") or {}
    error = record.get("error") or {}

    base = {
        "experiment_id": record["experiment_id"],
        "timestamp": record["timestamp"],
        "recorded_at": record.get("recorded_at", ""),
        "provenance": record["provenance"],
        "stage": record["stage"],
        "status": record["status"],
        "decision": record["decision"],
        "test_set_evaluated": str(bool(cv_protocol.get("test_set_evaluated", False))),
        "preprocessing_version": str(prep.get("version", "")),
        "git_commit": str(repro.get("git_commit_short") or repro.get("git_commit") or ""),
        "git_dirty": "" if repro.get("git_dirty") is None else str(repro["git_dirty"]),
        "error_type": str(error.get("error_type", "")),
        "snapshot_path": snapshot_rel,
    }

    models = record.get("models") or []
    if not models:
        empty_row = dict(base)
        empty_row["model"] = ""
        for metric_col in _REQUIRED_MODEL_METRICS:
            empty_row[metric_col] = ""
        return [empty_row]

    rows: list[dict[str, str]] = []
    for entry in models:
        row = dict(base)
        row["model"] = entry["model"]
        for metric_col in _REQUIRED_MODEL_METRICS:
            val = entry.get(metric_col)
            row[metric_col] = "" if val is None else repr(float(val))
        rows.append(row)
    return rows


def _format_markdown_entry(record: dict[str, Any], snapshot_rel: str) -> str:
    provenance_badge = (
        "Recovered from existing artifacts"
        if record["provenance"] == "recovered_from_artifacts"
        else "Recorded automatically"
    )
    repro = record.get("reproducibility") or {}
    prep = record.get("preprocessing_settings") or {}
    cv = record.get("cv_protocol") or {}
    split = record.get("split_metadata") or {}
    changes = record.get("changes") or []
    fixed = record.get("fixed_conditions") or []
    artifacts = record.get("artifacts") or {}
    models = record.get("models") or []
    error = record.get("error")

    lines = [
        f"## {record['experiment_id']} — {record['stage']} (`{record['status']}`)",
        "",
        f"- **Provenance:** `{provenance_badge}` (`{record['provenance']}`)",
        f"- **Experiment Timestamp:** `{record['timestamp']}`",
        f"- **Logged At:** `{record.get('recorded_at', record['timestamp'])}`",
        f"- **Status:** `{record['status']}`",
        f"- **Decision:** {record['decision']}",
        f"- **Canonical Snapshot:** `{snapshot_rel}`",
        "",
        "### Hypothesis & Context",
        f"- **Hypothesis:** {record['hypothesis']}",
        f"- **Reasoning:** {record['reasoning']}",
    ]

    if changes:
        lines.append("- **Changes:**")
        for item in changes:
            lines.append(f"  - {item}")
    if fixed:
        lines.append("- **Fixed Conditions:**")
        for item in fixed:
            lines.append(f"  - {item}")

    git_ref = repro.get("git_commit_short") or repro.get("git_commit")
    lines.extend(
        [
            "",
            "### Protocol & Preprocessing",
            f"- **Preprocessing:** `{json.dumps(prep, sort_keys=True)}`",
            f"- **Split Metadata:** `{json.dumps(split, sort_keys=True)}`",
            f"- **CV Protocol:** `{json.dumps(cv, sort_keys=True)}`",
            f"- **Reproducibility:** `git_commit={git_ref}`, "
            f"`git_branch={repro.get('git_branch')}`, `git_dirty={repro.get('git_dirty')}`, "
            f"`dataset_sha256={repro.get('dataset_sha256')}`, "
            f"`split_sha256={repro.get('split_sha256')}`, "
            f"`python={repro.get('python_version')}`",
        ]
    )

    if error is not None:
        lines.extend(
            [
                "",
                "### Failure Details",
                f"- **Error Type:** `{error.get('error_type')}`",
                f"- **Message:** {error.get('message')}",
            ]
        )

    if models:
        lines.extend(
            [
                "",
                "### Cross-Validation Results",
                "",
                "| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | "
                "CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m in models:
            rmse_str = (
                f"{_format_num(m.get('cv_rmse_mean'))} ± {_format_num(m.get('cv_rmse_std'))}"
                if m.get("cv_rmse_mean") is not None
                else "N/A"
            )
            mae_str = (
                f"{_format_num(m.get('cv_mae_mean'))} ± {_format_num(m.get('cv_mae_std'))}"
                if m.get("cv_mae_mean") is not None
                else "N/A"
            )
            r2_str = (
                f"{_format_num(m.get('cv_r2_mean'))} ± {_format_num(m.get('cv_r2_std'))}"
                if m.get("cv_r2_mean") is not None
                else "N/A"
            )
            fit_s = _format_num(m.get("fit_time_mean_s"), 2) or "N/A"
            tot_s = _format_num(m.get("total_cv_time_s"), 2) or "N/A"
            lines.append(
                f"| {m['model']} | {rmse_str} | {mae_str} | {r2_str} | {fit_s} | {tot_s} |"
            )

    if artifacts:
        lines.extend(["", "### Artifacts"])
        for label, value in artifacts.items():
            if isinstance(value, list):
                lines.append(f"- **{label}:**")
                for path_item in value:
                    lines.append(f"  - `{path_item}`")
            else:
                lines.append(f"- **{label}:** `{value}`")

    lines.extend(["", "---", ""])
    return "\n".join(lines)


def _write_snapshot_exclusively(snapshot_path: Path, payload_bytes: bytes) -> None:
    """Create snapshot atomically with O_CREAT|O_EXCL; unlink on partial-write failure."""
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    fd = os.open(snapshot_path, flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload_bytes)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        if snapshot_path.exists():
            snapshot_path.unlink(missing_ok=True)
        raise


def register_experiment(
    record: dict[str, Any],
    *,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
) -> dict[str, Path]:
    """Validate and immutably register one experiment across JSON, JSONL, CSV, and Markdown."""
    journal_dir = Path(journal_dir)
    normalized = json.loads(json.dumps(record, allow_nan=False))
    normalized.setdefault("recorded_at", datetime.now().isoformat(timespec="seconds"))
    normalized.setdefault("error", None)
    normalized.setdefault("models", [])

    validate_experiment_record(normalized)

    exp_id = normalized["experiment_id"]
    if exp_id in list_registered_ids(journal_dir):
        raise FileExistsError(
            f"Experiment ID '{exp_id}' is already registered in {journal_dir}; "
            "existing experiment records are immutable and cannot be overwritten."
        )

    snapshot_path = journal_dir / EXPERIMENTS_SUBDIR / f"{exp_id}.json"
    snapshot_rel = _to_repo_relative(snapshot_path)

    # Pre-serialize all outputs in memory before touching disk so failures leave no partial state.
    snapshot_bytes = (json.dumps(normalized, indent=2, allow_nan=False) + "\n").encode("utf-8")
    jsonl_line = json.dumps(normalized, separators=(",", ":"), allow_nan=False) + "\n"
    csv_rows = _build_csv_rows(normalized, snapshot_rel)
    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=CSV_COLUMNS)
    csv_path = journal_dir / CSV_FILENAME
    need_csv_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    if need_csv_header:
        writer.writeheader()
    writer.writerows(csv_rows)
    csv_chunk = csv_buf.getvalue()

    md_path = journal_dir / MD_FILENAME
    need_md_header = not md_path.is_file() or md_path.stat().st_size == 0
    md_prefix = (
        "# ADR Regression Experiment Journal\n\n"
        "Chronological, append-only record of ADR regression experiments. "
        "Canonical full records live under `experiments/<EXP-ID>.json`.\n\n"
        "**Status definitions:**\n"
        "- `reference`: Locked baseline anchor for comparison.\n"
        "- `completed`: Valid run finished; pending promotion review (not yet accepted).\n"
        "- `accepted`: Promoted over prior reference/accepted configuration on CV criteria.\n"
        "- `rejected`: Valid completed run that did not meet promotion criteria.\n"
        "- `failed`: Run aborted with an error before producing valid metrics.\n\n"
        "---\n\n"
        if need_md_header
        else ""
    )
    md_chunk = md_prefix + _format_markdown_entry(normalized, snapshot_rel)

    # Commit immutable snapshot first (OS-enforced no-overwrite), then append registries.
    journal_dir.mkdir(parents=True, exist_ok=True)
    _write_snapshot_exclusively(snapshot_path, snapshot_bytes)

    jsonl_path = journal_dir / JSONL_FILENAME
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(jsonl_line)

    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        fh.write(csv_chunk)

    with md_path.open("a", encoding="utf-8") as fh:
        fh.write(md_chunk)

    return {
        "snapshot_json": snapshot_path,
        "registry_jsonl": jsonl_path,
        "registry_csv": csv_path,
        "journal_md": md_path,
    }


def register_failed_experiment(
    *,
    experiment_id: str,
    stage: str,
    hypothesis: str,
    error_type: str,
    error_message: str,
    changes: list[str] | None = None,
    fixed_conditions: list[str] | None = None,
    preprocessing_settings: dict[str, Any] | None = None,
    split_metadata: dict[str, Any] | None = None,
    cv_protocol: dict[str, Any] | None = None,
    decision: str = "Aborted due to error; investigate before retrying",
    reasoning: str = "Experiment failed before producing valid CV metrics.",
    artifacts: dict[str, Any] | None = None,
    reproducibility: dict[str, Any] | None = None,
    provenance: str = "recorded_automatically",
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
) -> dict[str, Path]:
    """Log a failed experiment even when no valid performance metrics were produced."""
    now = datetime.now().isoformat(timespec="seconds")
    record = {
        "experiment_id": experiment_id,
        "timestamp": now,
        "recorded_at": now,
        "provenance": provenance,
        "stage": stage,
        "status": "failed",
        "hypothesis": hypothesis,
        "changes": list(changes or []),
        "fixed_conditions": list(fixed_conditions or []),
        "preprocessing_settings": dict(preprocessing_settings or {}),
        "split_metadata": dict(split_metadata or {}),
        "cv_protocol": dict(cv_protocol or {"test_set_evaluated": False}),
        "reproducibility": (
            reproducibility
            if reproducibility is not None
            else capture_reproducibility_context(include_environment=True)
        ),
        "models": [],
        "error": {
            "error_type": error_type,
            "message": error_message,
        },
        "decision": decision,
        "reasoning": reasoning,
        "artifacts": dict(artifacts or {}),
    }
    return register_experiment(record, journal_dir=journal_dir)


def recover_baseline_v1_record(
    *,
    experiment_id: str = "EXP-0001",
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Build the EXP-0001 reference record strictly from existing baseline artifacts."""
    results_dir = Path(results_dir)
    json_path = results_dir / "baseline_v1_cv_results.json"
    csv_path = results_dir / "baseline_v1_cv_results.csv"
    md_path = results_dir / "baseline_v1_comparison.md"
    split_path = results_dir / "train_test_split_v1.json"
    figures_dir = results_dir / "figures"

    if not json_path.is_file():
        raise FileNotFoundError(f"Baseline CV JSON artifact not found: {json_path}")
    if not split_path.is_file():
        raise FileNotFoundError(f"Baseline split JSON artifact not found: {split_path}")

    baseline_data = json.loads(json_path.read_text(encoding="utf-8"))
    split_data = json.loads(split_path.read_text(encoding="utf-8"))

    repro = capture_reproducibility_context(
        dataset_path=None,
        split_path=split_path,
        include_environment=False,
    )
    repro["dataset_path"] = _to_repo_relative(
        split_data.get("dataset_path") or baseline_data.get("dataset_path", "")
    )
    repro["dataset_sha256"] = split_data.get("dataset_sha256")
    repro["historical_note"] = (
        "Recovered from existing baseline_v1_cv_results.json and train_test_split_v1.json; "
        "runtime Python/OS/package versions were not recorded in the original artifact "
        "and are intentionally left null."
    )

    fold_details = baseline_data.get("fold_details", {})
    models: list[dict[str, Any]] = []
    for row in baseline_data.get("summary", []):
        name = row["model"]
        details = fold_details.get(name, {})
        models.append(
            {
                "model": name,
                "estimator_class": details.get("estimator_class", name),
                "estimator_params": details.get("estimator_params", {}),
                "cv_rmse_mean": float(row["cv_rmse_mean"]),
                "cv_rmse_std": float(row["cv_rmse_std"]),
                "cv_mae_mean": float(row["cv_mae_mean"]),
                "cv_mae_std": float(row["cv_mae_std"]),
                "cv_r2_mean": float(row["cv_r2_mean"]),
                "cv_r2_std": float(row["cv_r2_std"]),
                "fit_time_mean_s": float(row["fit_time_mean_s"]),
                "total_cv_time_s": float(row["total_cv_time_s"]),
                "fold_rmse": [float(v) for v in details.get("fold_rmse", [])] or None,
                "fold_mae": [float(v) for v in details.get("fold_mae", [])] or None,
                "fold_r2": [float(v) for v in details.get("fold_r2", [])] or None,
                "fold_fit_time_s": [float(v) for v in details.get("fold_fit_time_s", [])] or None,
            }
        )

    figure_paths = sorted(
        _to_repo_relative(p)
        for p in figures_dir.glob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".pdf"}
    )
    artifacts: dict[str, Any] = {
        "split_json": _to_repo_relative(split_path),
        "results_json": _to_repo_relative(json_path),
    }
    if csv_path.is_file():
        artifacts["results_csv"] = _to_repo_relative(csv_path)
    if md_path.is_file():
        artifacts["comparison_md"] = _to_repo_relative(md_path)
    if figure_paths:
        artifacts["figures"] = figure_paths

    best = min(models, key=lambda m: m["cv_rmse_mean"])
    dummy = next((m for m in models if m["model"] == "DummyRegressor"), None)
    dummy_note = (
        f" compared to DummyRegressor ({dummy['cv_rmse_mean']:.4f} ± {dummy['cv_rmse_std']:.4f})"
        if dummy
        else ""
    )

    return {
        "experiment_id": experiment_id,
        "timestamp": str(baseline_data["created_at"]),
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": "recovered_from_artifacts",
        "stage": "baseline_comparison",
        "status": "reference",
        "hypothesis": (
            "Establish an untuned 5-fold CV baseline across six representative regressor families "
            "using Version 1 leakage-free preprocessing on the cleaned City Hotel (H2) dataset."
        ),
        "changes": [
            "Initial Version 1 baseline reference (no changes relative to Version 1 defaults).",
        ],
        "fixed_conditions": [
            f"Target: {baseline_data.get('target', 'ADR')} (original ADR units).",
            "Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).",
            "Split: 80/20 stratified on ADR == 0 (seed=42); held-out 10,610 test rows untouched.",
            "Validation: 5-fold KFold(shuffle=True, random_state=42) on 42,440 training rows.",
            "Preprocessing fitted strictly inside each CV fold; no hyperparameter tuning.",
        ],
        "preprocessing_settings": {
            "version": baseline_data.get("preprocessing_version", "v1"),
            "module": "models/shared/preprocessing/regression.py",
            "defaults": baseline_data.get("preprocessing_defaults", {}),
            "n_input_features": baseline_data.get("n_input_features"),
            "features": baseline_data.get("features", []),
        },
        "split_metadata": {
            "created_at": split_data.get("created_at"),
            "n_rows": split_data.get("n_rows"),
            "n_train": split_data.get("n_train"),
            "n_test": split_data.get("n_test"),
            "test_size": split_data.get("test_size"),
            "random_state": split_data.get("random_state"),
            "stratify": split_data.get("stratify"),
        },
        "cv_protocol": baseline_data.get("cv_protocol", {"test_set_evaluated": False}),
        "reproducibility": repro,
        "models": models,
        "error": None,
        "decision": "Register as locked Version 1 reference baseline (no model selection yet)",
        "reasoning": (
            f"All trained baseline models outperformed DummyRegressor on 5-fold training CV; "
            f"{best['model']} achieved the lowest untuned CV RMSE "
            f"({best['cv_rmse_mean']:.4f} ± {best['cv_rmse_std']:.4f}, "
            f"MAE {best['cv_mae_mean']:.4f} ± {best['cv_mae_std']:.4f}, "
            f"R² {best['cv_r2_mean']:.4f} ± {best['cv_r2_std']:.4f}){dummy_note}. "
            "Held-out test set remains untouched; future preprocessing and tuning experiments "
            "will be compared directly against this reference."
        ),
        "artifacts": artifacts,
    }


def register_baseline_v1_from_artifacts(
    *,
    experiment_id: str = "EXP-0001",
    results_dir: Path = DEFAULT_RESULTS_DIR,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
) -> dict[str, Path]:
    """Recover and immutably register the Version 1 baseline reference experiment."""
    record = recover_baseline_v1_record(
        experiment_id=experiment_id,
        results_dir=results_dir,
    )
    return register_experiment(record, journal_dir=journal_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Manage the immutable ADR regression experiment journal."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    boot = sub.add_parser(
        "bootstrap-baseline",
        help="Recover and register the existing Version 1 baseline artifacts as EXP-0001.",
    )
    boot.add_argument("--experiment-id", default="EXP-0001")
    boot.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    boot.add_argument("--journal-dir", type=Path, default=DEFAULT_JOURNAL_DIR)

    args = parser.parse_args(argv)
    if args.command == "bootstrap-baseline":
        paths = register_baseline_v1_from_artifacts(
            experiment_id=args.experiment_id,
            results_dir=args.results_dir,
            journal_dir=args.journal_dir,
        )
        for label, path in paths.items():
            print(f"[{label}] {path}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
