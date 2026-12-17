"""Filesystem locations shared by the Streamlit workbench, serving layer and tests.

Defaults are absolute paths anchored at the repository root so commands behave
consistently regardless of the working directory. Set ``HOTEL_BOOKING_ROOT`` to
point the workbench at a staged bundle (e.g. hosted Vercel deployment or CI).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV_VAR = "HOTEL_BOOKING_ROOT"


def detect_project_root() -> Path:
    """Return the repository root, honouring ``HOTEL_BOOKING_ROOT``."""
    override = os.getenv(ROOT_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()

    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    # src/hotel_booking/utils/paths.py -> repository root.
    return module_path.parents[3]


PROJECT_ROOT = detect_project_root()


def resolve_path(path: str | Path, *, base: Path | None = None) -> Path:
    """Resolve *path* against *base* (default: the project root) if relative."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return (base or PROJECT_ROOT) / candidate


def default_data_path() -> Path:
    """The City Hotel H2 CSV used by dataset health and EDA checks."""
    return PROJECT_ROOT / "data" / "raw" / "H2.csv"


def default_output_dir() -> Path:
    """Directory for generated outputs, plots and logs (ignored by Git)."""
    return PROJECT_ROOT / "outputs"


def default_models_dir() -> Path:
    """Root directory containing local trained model artifacts."""
    return PROJECT_ROOT / "outputs" / "models"


def default_report_dir() -> Path:
    """Directory for curated workbench summary CSVs and Markdown reports."""
    return PROJECT_ROOT / "docs" / "reports"


def default_artifact_dirs() -> list[Path]:
    """Ordered local directories scanned for saved model artifacts."""
    return [
        default_models_dir() / "regression",
        default_models_dir() / "classification",
        default_models_dir() / "clustering",
        PROJECT_ROOT / "artifacts",
    ]
