"""Lightweight tests for baseline ADR regression CV visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hotel_booking.regression.baseline_plots import (
    generate_baseline_plots,
    load_cv_results,
    main,
)


def _write_sample_results(directory: Path, *, include_json: bool = True) -> tuple[Path, Path]:
    df = pd.DataFrame(
        [
            {
                "model": "RandomForestRegressor",
                "cv_rmse_mean": 18.71,
                "cv_rmse_std": 0.28,
                "cv_mae_mean": 10.63,
                "cv_mae_std": 0.18,
                "cv_r2_mean": 0.8019,
                "cv_r2_std": 0.0089,
                "fit_time_mean_s": 93.52,
                "total_cv_time_s": 469.09,
            },
            {
                "model": "GradientBoostingRegressor",
                "cv_rmse_mean": 21.91,
                "cv_rmse_std": 0.14,
                "cv_mae_mean": 15.17,
                "cv_mae_std": 0.18,
                "cv_r2_mean": 0.7285,
                "cv_r2_std": 0.0076,
                "fit_time_mean_s": 7.66,
                "total_cv_time_s": 39.11,
            },
            {
                "model": "Ridge",
                "cv_rmse_mean": 22.56,
                "cv_rmse_std": 0.22,
                "cv_mae_mean": 15.29,
                "cv_mae_std": 0.20,
                "cv_r2_mean": 0.7121,
                "cv_r2_std": 0.0093,
                "fit_time_mean_s": 0.63,
                "total_cv_time_s": 3.53,
            },
            {
                "model": "DecisionTreeRegressor",
                "cv_rmse_mean": 24.39,
                "cv_rmse_std": 0.41,
                "cv_mae_mean": 13.01,
                "cv_mae_std": 0.16,
                "cv_r2_mean": 0.6635,
                "cv_r2_std": 0.0138,
                "fit_time_mean_s": 4.90,
                "total_cv_time_s": 24.90,
            },
            {
                "model": "DummyRegressor",
                "cv_rmse_mean": 42.06,
                "cv_rmse_std": 0.37,
                "cv_mae_mean": 31.87,
                "cv_mae_std": 0.26,
                "cv_r2_mean": -0.0004,
                "cv_r2_std": 0.0004,
                "fit_time_mean_s": 0.41,
                "total_cv_time_s": 2.58,
            },
        ]
    )
    csv_path = directory / "baseline_v1_cv_results.csv"
    df.to_csv(csv_path, index=False)

    json_path = directory / "baseline_v1_cv_results.json"
    if include_json:
        payload = {
            "preprocessing_version": "v1",
            "split_summary": {"n_train": 42440, "n_test": 10610},
            "cv_protocol": {"n_splits": 5, "test_set_evaluated": False},
            "fold_details": {
                row["model"]: {
                    "fold_fit_time_s": [
                        row["fit_time_mean_s"] * 0.95,
                        row["fit_time_mean_s"] * 1.05,
                    ]
                }
                for _, row in df.iterrows()
            },
        }
        json_path.write_text(json.dumps(payload), encoding="utf-8")
    return csv_path, json_path


def test_generate_baseline_plots_writes_png_and_pdf_without_mutating_inputs(
    tmp_path: Path,
) -> None:
    csv_path, json_path = _write_sample_results(tmp_path, include_json=True)
    csv_before = csv_path.read_bytes()
    json_before = json_path.read_bytes()
    out_dir = tmp_path / "figures"

    outputs = generate_baseline_plots(csv_path=csv_path, output_dir=out_dir, dpi=150, save_pdf=True)

    assert set(outputs.keys()) == {"cv_rmse", "cv_mae", "cv_r2", "fit_time"}
    for paths in outputs.values():
        assert len(paths) == 2
        png_path, pdf_path = paths
        assert png_path.suffix == ".png" and png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert pdf_path.suffix == ".pdf" and pdf_path.read_bytes()[:5] == b"%PDF-"

    assert csv_path.read_bytes() == csv_before
    assert json_path.read_bytes() == json_before


def test_generate_baseline_plots_works_with_csv_only(tmp_path: Path) -> None:
    csv_path, _ = _write_sample_results(tmp_path, include_json=False)
    out_dir = tmp_path / "figures"

    outputs = generate_baseline_plots(
        csv_path=csv_path,
        output_dir=out_dir,
        dpi=100,
        save_pdf=False,
    )

    for paths in outputs.values():
        assert len(paths) == 1
        assert paths[0].is_file() and paths[0].suffix == ".png"


def test_load_cv_results_rejects_test_evaluated_json_and_missing_columns(tmp_path: Path) -> None:
    csv_path, json_path = _write_sample_results(tmp_path, include_json=True)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload["cv_protocol"]["test_set_evaluated"] = True
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="test_set_evaluated"):
        load_cv_results(csv_path=csv_path, json_path=json_path)

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"model": ["Ridge"]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_cv_results(csv_path=bad_csv)


def test_cli_generates_figures_with_no_pdf_flag(tmp_path: Path, capsys) -> None:
    csv_path, _ = _write_sample_results(tmp_path, include_json=True)
    out_dir = tmp_path / "cli_figs"

    rc = main(["--csv", str(csv_path), "--output-dir", str(out_dir), "--dpi", "100", "--no-pdf"])

    assert rc == 0
    captured = capsys.readouterr().out
    assert "[cv_rmse]" in captured
    assert "[fit_time]" in captured
    assert len(list(out_dir.glob("*.png"))) == 4
    assert len(list(out_dir.glob("*.pdf"))) == 0
