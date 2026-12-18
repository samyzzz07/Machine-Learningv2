"""Stage only workbench code and aggregate reports for a hosted Vercel deployment."""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy/vercel"
BUNDLE = DEPLOY / "bundle"
SOURCES = (
    "app.py",
    "models/__init__.py",
    "models/shared/__init__.py",
    "models/shared/data/*.py",
    "models/shared/services/*.py",
    "src/hotel_booking/__init__.py",
    "src/hotel_booking/data/__init__.py",
    "src/hotel_booking/data/load.py",
    "src/hotel_booking/data/profiling.py",
    "src/hotel_booking/data/validate.py",
    "src/hotel_booking/services/__init__.py",
    "src/hotel_booking/services/analysis.py",
    "src/hotel_booking/serving/*.py",
    "src/hotel_booking/ui/*.py",
    "src/hotel_booking/ui/workbench.css",
    "src/hotel_booking/utils/*.py",
    "docs/reports/*_summary.csv",
    "docs/reports/ensemble_breakdown.csv",
    "docs/reports/dataset_profile.json",
    "docs/reports/*.md",
    "docs/reports/diagnostics/**/*.csv",
)


def main() -> None:
    for pattern in SOURCES:
        for source in ROOT.glob(pattern):
            if not source.is_file():
                continue
            target = BUNDLE / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)

    config = DEPLOY / ".streamlit/config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        (ROOT / ".streamlit/config.toml").read_text(encoding="utf-8")
        + '\n[server]\nheadless = true\nfileWatcherType = "none"\n'
        + "\n[browser]\ngatherUsageStats = false\n",
        encoding="utf-8",
    )
    print(f"Staged hosted workbench bundle into {BUNDLE}")


if __name__ == "__main__":
    main()
