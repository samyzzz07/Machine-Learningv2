"""Publication-quality visualizations for baseline ADR regression CV results.

Reads only saved training-set cross-validation outputs produced by
``baseline_comparison.py`` (CSV and optional JSON metadata). Never loads raw
data, touches the held-out test set, or retrains models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = REPO_ROOT / "outputs" / "results" / "regression"
DEFAULT_CSV_PATH = DEFAULT_RESULTS_DIR / "baseline_v1_cv_results.csv"
DEFAULT_JSON_PATH = DEFAULT_RESULTS_DIR / "baseline_v1_cv_results.json"
DEFAULT_FIGURES_DIR = DEFAULT_RESULTS_DIR / "figures"

REQUIRED_COLUMNS = (
    "model",
    "cv_rmse_mean",
    "cv_rmse_std",
    "cv_mae_mean",
    "cv_mae_std",
    "cv_r2_mean",
    "cv_r2_std",
    "fit_time_mean_s",
)

# Colorblind-friendly semantic palettes distinguishing error metrics, R², and timing.
_ERROR_PALETTE = {
    "best": "#1B4F72",
    "standard": "#4A90B8",
    "dummy": "#95A5A6",
}
_SCORE_PALETTE = {
    "best": "#145A32",
    "standard": "#2E8B57",
    "dummy": "#95A5A6",
}
_TIME_PALETTE = {
    "slowest": "#A04000",
    "standard": "#D4843E",
    "dummy": "#95A5A6",
}


def load_cv_results(
    csv_path: Path = DEFAULT_CSV_PATH,
    json_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load saved CV summary metrics and optional JSON metadata without mutating files."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CV results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CV results CSV is missing required columns: {missing}")
    if df.empty:
        raise ValueError("CV results CSV contains zero rows.")

    metadata: dict[str, Any] = {}
    resolved_json = json_path if json_path is not None else csv_path.with_suffix(".json")
    if resolved_json.is_file():
        metadata = json.loads(resolved_json.read_text(encoding="utf-8"))
        cv_protocol = metadata.get("cv_protocol", {})
        if cv_protocol.get("test_set_evaluated") is True:
            raise ValueError(
                "Refusing to plot results marked with test_set_evaluated=True; "
                "this module is restricted to training-set CV results only."
            )
        fold_details = metadata.get("fold_details", {})
        if fold_details and "fit_time_std_s" not in df.columns:
            fit_stds = []
            for model_name in df["model"]:
                times = fold_details.get(model_name, {}).get("fold_fit_time_s")
                fit_stds.append(float(np.std(times)) if times else np.nan)
            df = df.copy()
            df["fit_time_std_s"] = fit_stds

    return df, metadata


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.8,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _subtitle_from_metadata(metadata: dict[str, Any], direction_note: str) -> str:
    cv_folds = metadata.get("cv_protocol", {}).get("n_splits", 5)
    n_train = metadata.get("split_summary", {}).get("n_train")
    prep_ver = metadata.get("preprocessing_version", "v1").upper()
    parts = [direction_note, f"{cv_folds}-fold training CV", f"Preprocessing {prep_ver}"]
    if n_train is not None:
        parts.append(f"n_train={int(n_train):,}")
    parts.append("held-out test set untouched")
    return " | ".join(parts)


def _save_figure(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
    *,
    dpi: int = 300,
    save_pdf: bool = True,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    png_path = output_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    saved.append(png_path)
    if save_pdf:
        pdf_path = output_dir / f"{stem}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        saved.append(pdf_path)
    plt.close(fig)
    return saved


def _bar_colors(
    models: list[str],
    best_model: str,
    palette: dict[str, str],
    highlight_key: str = "best",
) -> list[str]:
    colors = []
    for name in models:
        if name == "DummyRegressor":
            colors.append(palette["dummy"])
        elif name == best_model:
            colors.append(palette[highlight_key])
        else:
            colors.append(palette["standard"])
    return colors


def _add_legend(
    ax: plt.Axes,
    palette: dict[str, str],
    best_label: str,
    highlight_key: str,
    loc: str = "upper right",
) -> None:
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=palette[highlight_key], label=best_label),
        Patch(facecolor=palette["standard"], label="Other baseline models"),
        Patch(facecolor=palette["dummy"], label="DummyRegressor (reference)"),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.8,
    )


def _style_horizontal_axes(ax: plt.Axes) -> None:
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#888888")
    ax.set_axisbelow(True)


def plot_error_metric(
    df: pd.DataFrame,
    *,
    mean_col: str,
    std_col: str,
    metric_label: str,
    title: str,
    xlabel: str,
    output_dir: Path,
    stem: str,
    metadata: dict[str, Any] | None = None,
    dpi: int = 300,
    save_pdf: bool = True,
) -> list[Path]:
    """Plot a lower-is-better CV error metric (RMSE or MAE) sorted best-to-worst."""
    _apply_pub_style()
    ordered = df.sort_values(mean_col, ascending=True).reset_index(drop=True)
    models = ordered["model"].tolist()
    means = ordered[mean_col].to_numpy(dtype=float)
    stds = ordered[std_col].to_numpy(dtype=float)

    best_model = next((m for m in models if m != "DummyRegressor"), models[0])
    colors = _bar_colors(models, best_model, _ERROR_PALETTE, highlight_key="best")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y_pos = np.arange(len(models))
    ax.barh(
        y_pos,
        means,
        xerr=stds,
        color=colors,
        height=0.62,
        edgecolor="#222222",
        linewidth=0.5,
        error_kw={"ecolor": "#222222", "elinewidth": 1.2, "capsize": 3.5, "capthick": 1.1},
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models)
    _style_horizontal_axes(ax)

    max_right = float(np.max(means + stds))
    ax.set_xlim(0.0, max_right * 1.24)
    offset = max_right * 0.018
    for idx, (m, s) in enumerate(zip(means, stds, strict=True)):
        ax.text(
            m + s + offset,
            idx,
            f"{m:.2f} ± {s:.2f}",
            va="center",
            ha="left",
            fontsize=9.2,
            color="#222222",
            fontweight="bold" if models[idx] == best_model else "normal",
        )

    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=22)
    subtitle = _subtitle_from_metadata(metadata or {}, f"Lower {metric_label} is better ↓")
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.8, color="#555555")
    _add_legend(
        ax,
        _ERROR_PALETTE,
        f"Best CV {metric_label}",
        highlight_key="best",
        loc="upper right",
    )

    fig.tight_layout()
    return _save_figure(fig, output_dir, stem, dpi=dpi, save_pdf=save_pdf)


def plot_cv_rmse(
    df: pd.DataFrame,
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
    *,
    dpi: int = 300,
    save_pdf: bool = True,
) -> list[Path]:
    """Generate the 5-fold CV RMSE comparison chart (sorted best to worst)."""
    return plot_error_metric(
        df,
        mean_col="cv_rmse_mean",
        std_col="cv_rmse_std",
        metric_label="RMSE",
        title="Baseline ADR Regression — Mean 5-Fold CV RMSE",
        xlabel="5-Fold CV RMSE (ADR currency units / night; error bars = ±1 SD)",
        output_dir=output_dir,
        stem="cv_rmse_comparison",
        metadata=metadata,
        dpi=dpi,
        save_pdf=save_pdf,
    )


def plot_cv_mae(
    df: pd.DataFrame,
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
    *,
    dpi: int = 300,
    save_pdf: bool = True,
) -> list[Path]:
    """Generate the 5-fold CV MAE comparison chart (sorted best to worst)."""
    return plot_error_metric(
        df,
        mean_col="cv_mae_mean",
        std_col="cv_mae_std",
        metric_label="MAE",
        title="Baseline ADR Regression — Mean 5-Fold CV MAE",
        xlabel="5-Fold CV MAE (ADR currency units / night; error bars = ±1 SD)",
        output_dir=output_dir,
        stem="cv_mae_comparison",
        metadata=metadata,
        dpi=dpi,
        save_pdf=save_pdf,
    )


def plot_cv_r2(
    df: pd.DataFrame,
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
    *,
    dpi: int = 300,
    save_pdf: bool = True,
) -> list[Path]:
    """Generate the 5-fold CV R² comparison chart (higher is better, sorted best to worst)."""
    _apply_pub_style()
    ordered = df.sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
    models = ordered["model"].tolist()
    means = ordered["cv_r2_mean"].to_numpy(dtype=float)
    stds = ordered["cv_r2_std"].to_numpy(dtype=float)

    best_model = next((m for m in models if m != "DummyRegressor"), models[0])
    colors = _bar_colors(models, best_model, _SCORE_PALETTE, highlight_key="best")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y_pos = np.arange(len(models))
    ax.barh(
        y_pos,
        means,
        xerr=stds,
        color=colors,
        height=0.62,
        edgecolor="#222222",
        linewidth=0.5,
        error_kw={"ecolor": "#222222", "elinewidth": 1.2, "capsize": 3.5, "capthick": 1.1},
    )

    ax.axvline(0.0, color="#666666", linestyle=":", linewidth=1.1, zorder=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models)
    _style_horizontal_axes(ax)

    min_left = min(-0.05, float(np.min(means - stds)) - 0.05)
    max_right = max(1.0, float(np.max(means + stds)) + 0.18)
    ax.set_xlim(min_left, min(max_right, 1.05))

    for idx, (m, s) in enumerate(zip(means, stds, strict=True)):
        x_text = max(m + s, 0.0) + 0.018
        ax.text(
            x_text,
            idx,
            f"{m:.4f} ± {s:.4f}",
            va="center",
            ha="left",
            fontsize=9.2,
            color="#222222",
            fontweight="bold" if models[idx] == best_model else "normal",
        )

    ax.set_xlabel(
        "5-Fold CV R² (dimensionless proportion of variance explained; error bars = ±1 SD)"
    )
    ax.set_title(
        "Baseline ADR Regression — Mean 5-Fold CV R² (Higher Is Better)",
        loc="left",
        pad=22,
    )
    subtitle = _subtitle_from_metadata(
        metadata or {},
        "Higher R² is better ↑ (0 = mean baseline)",
    )
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.6, color="#1E6B42")
    _add_legend(ax, _SCORE_PALETTE, "Highest CV R²", highlight_key="best", loc="lower right")

    fig.tight_layout()
    return _save_figure(fig, output_dir, "cv_r2_comparison", dpi=dpi, save_pdf=save_pdf)


def plot_fit_time(
    df: pd.DataFrame,
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
    *,
    dpi: int = 300,
    save_pdf: bool = True,
) -> list[Path]:
    """Generate the per-fold fit-time chart with explicit environment-dependence labeling."""
    _apply_pub_style()
    ordered = df.sort_values("fit_time_mean_s", ascending=True).reset_index(drop=True)
    models = ordered["model"].tolist()
    means = ordered["fit_time_mean_s"].to_numpy(dtype=float)
    has_std = "fit_time_std_s" in ordered.columns and ordered["fit_time_std_s"].notna().all()
    stds = ordered["fit_time_std_s"].to_numpy(dtype=float) if has_std else None

    slowest_model = models[-1]
    colors = _bar_colors(models, slowest_model, _TIME_PALETTE, highlight_key="slowest")

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    y_pos = np.arange(len(models))
    use_log = bool(np.min(means) > 0 and (np.max(means) / np.min(means)) >= 20.0)

    bar_kwargs: dict[str, Any] = {
        "color": colors,
        "height": 0.62,
        "edgecolor": "#222222",
        "linewidth": 0.5,
    }
    if stds is not None and not use_log:
        bar_kwargs["xerr"] = stds
        bar_kwargs["error_kw"] = {
            "ecolor": "#222222",
            "elinewidth": 1.2,
            "capsize": 3.5,
            "capthick": 1.1,
        }
    elif stds is not None and use_log:
        # Keep lower error bars strictly positive on log axes.
        lower_err = np.minimum(stds, means * 0.9)
        bar_kwargs["xerr"] = np.vstack([lower_err, stds])
        bar_kwargs["error_kw"] = {
            "ecolor": "#222222",
            "elinewidth": 1.2,
            "capsize": 3.5,
            "capthick": 1.1,
        }

    ax.barh(y_pos, means, **bar_kwargs)
    if use_log:
        ax.set_xscale("log")
        ax.set_xlim(np.min(means) * 0.5, np.max(means) * 3.8)
    else:
        max_val = float(np.max(means + (stds if stds is not None else 0.0)))
        ax.set_xlim(0.0, max_val * 1.28)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models)
    _style_horizontal_axes(ax)

    for idx, mean_s in enumerate(means):
        if stds is not None:
            label = f"{mean_s:.2f} ± {stds[idx]:.2f} s"
            anchor = mean_s + stds[idx]
        else:
            label = f"{mean_s:.2f} s"
            anchor = mean_s
        x_text = anchor * 1.12 if use_log else anchor + float(np.max(means)) * 0.02
        ax.text(
            x_text,
            idx,
            label,
            va="center",
            ha="left",
            fontsize=9.2,
            color="#222222",
            fontweight="bold" if models[idx] == slowest_model else "normal",
        )

    scale_note = "seconds, log scale" if use_log else "seconds"
    ax.set_xlabel(f"Mean Per-Fold Fit Time ({scale_note}; includes in-fold V1 preprocessing)")
    ax.set_title("Baseline ADR Regression — Mean Per-Fold Fit Time", loc="left", pad=22)
    subtitle = _subtitle_from_metadata(
        metadata or {},
        "Faster is lower ↓ (environment-dependent timing)",
    )
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.8, color="#7E3F0D")
    _add_legend(
        ax,
        _TIME_PALETTE,
        "Slowest baseline model",
        highlight_key="slowest",
        loc="upper right",
    )

    fig.text(
        0.01,
        -0.02,
        "Note: Wall-clock fit time is environment-dependent (hardware, CPU count, OS load, "
        "sparse matrix layout, and n_jobs=-1 for RandomForestRegressor).",
        fontsize=8.3,
        style="italic",
        color="#555555",
    )

    fig.tight_layout()
    return _save_figure(fig, output_dir, "fit_time_comparison", dpi=dpi, save_pdf=save_pdf)


def generate_baseline_plots(
    *,
    csv_path: Path = DEFAULT_CSV_PATH,
    json_path: Path | None = None,
    output_dir: Path = DEFAULT_FIGURES_DIR,
    dpi: int = 300,
    save_pdf: bool = True,
) -> dict[str, list[Path]]:
    """Generate all four baseline CV comparison charts from saved CV results."""
    df, metadata = load_cv_results(csv_path=csv_path, json_path=json_path)
    return {
        "cv_rmse": plot_cv_rmse(df, output_dir, metadata, dpi=dpi, save_pdf=save_pdf),
        "cv_mae": plot_cv_mae(df, output_dir, metadata, dpi=dpi, save_pdf=save_pdf),
        "cv_r2": plot_cv_r2(df, output_dir, metadata, dpi=dpi, save_pdf=save_pdf),
        "fit_time": plot_fit_time(df, output_dir, metadata, dpi=dpi, save_pdf=save_pdf),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate publication-quality baseline ADR regression CV charts from saved results."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help=f"Path to saved CV results CSV (default: {DEFAULT_CSV_PATH})",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to saved CV results JSON (default: sibling .json of --csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help=f"Output directory for PNG/PDF figures (default: {DEFAULT_FIGURES_DIR})",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution in DPI for PNG files (default: 300).",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Skip PDF export and save PNG files only.",
    )
    args = parser.parse_args(argv)

    outputs = generate_baseline_plots(
        csv_path=args.csv,
        json_path=args.json,
        output_dir=args.output_dir,
        dpi=args.dpi,
        save_pdf=not args.no_pdf,
    )
    for chart_name, paths in outputs.items():
        for path in paths:
            print(f"[{chart_name}] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
