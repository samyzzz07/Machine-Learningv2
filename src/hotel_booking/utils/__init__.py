"""Shared filesystem and runtime utilities for the Hotel Booking ML workbench."""

from hotel_booking.utils.paths import (
    PROJECT_ROOT,
    ROOT_ENV_VAR,
    default_artifact_dirs,
    default_data_path,
    default_models_dir,
    default_output_dir,
    default_report_dir,
    detect_project_root,
    resolve_path,
)

__all__ = [
    "PROJECT_ROOT",
    "ROOT_ENV_VAR",
    "default_artifact_dirs",
    "default_data_path",
    "default_models_dir",
    "default_output_dir",
    "default_report_dir",
    "detect_project_root",
    "resolve_path",
]
