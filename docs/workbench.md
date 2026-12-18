# Hotel Booking ML — Streamlit Workbench Guide

## Running locally

From the repository root with `.venv` active:

```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.address 127.0.0.1
```

Optional animated `thinking-orbs` canvas engine (if Node/npm is installed; otherwise the built-in JS canvas orb fallback runs automatically):

```powershell
npm ci --ignore-scripts
```

## Workspace views

1. **Rankings & Leaderboard** — Filterable CV & holdout leaderboards across **Regression (RMSE €)**, **Classification (ROC-AUC)**, and **Clustering (Silhouette)**, with paired score bars, Δ vs. best baseline chart, ensemble membership, CSV export, and one-click *Predict with leader* / *Compare top 3* shortcuts.
2. **Reports & Diagnostics** — Split & leakage contract provenance, task-specific Altair diagnostics, downloadable CSV/Markdown exports, and tabbed Markdown reports (`Task Report`, `Leaderboard`, `Final Recommendation`).
3. **Live Inference** — Inline **Model to use** dropdown (or multi-select in *Multi-Model Compare* mode), guided grouped booking form + presets, Raw JSON editor, and **Batch CSV** scoring (up to 100 bookings / 2 MB) with template download and local JSONL logging (`outputs/live_inference_log.jsonl`).
4. **Dataset Health & EDA** — Profiles local `data/raw/H2.csv` (or aggregate `docs/reports/dataset_profile.json` in hosted mode) and displays saved EDA figures from `outputs/eda/`.

## Model artifact locations

| Track | Folder | Status |
|---|---|---|
| **Classification** | `outputs/models/classification/` | 36 fitted `.joblib` models installed (35 individual + Experiment 10 stack). Non-NN models run without PyTorch; NN & Experiment 10 require `torch`. |
| **Clustering** | `outputs/models/clustering/` | 15 `.pkl` models consolidated (13 directly callable for live segment assignment; 4 GMM variants also output segment membership probabilities). |
| **Regression** | `outputs/models/regression/` (or `artifacts/`) | Place fitted regression `.joblib`/`.pkl` artifacts here; until supplied, Live Inference uses clearly badged **Demo** rules. |

## Replacing placeholder diagnostic CSVs

Run `python scripts/build_workbench_reports.py` to refresh `docs/reports/` from tracked JSONs, Markdown reports, and `data/raw/H2.csv` (existing non-placeholder diagnostic CSVs are preserved).

To populate currently pending diagnostic charts, replace these placeholder CSVs in place:

- `docs/reports/diagnostics/classification/threshold_analysis.csv` (`threshold,f1,precision,recall,balanced_accuracy`)
- `docs/reports/diagnostics/classification/reliability_table.csv` (`bin,mean_predicted,observed_rate,n`)
- `docs/reports/diagnostics/classification/permutation_importance.csv` (`feature,importance_mean,importance_std`)
- `docs/reports/diagnostics/classification/cv_folds.csv` (`fold,model,val_roc_auc,val_pr_auc,val_f1`)
- `docs/reports/diagnostics/regression/permutation_importance.csv` (`feature,importance_mean,importance_std`)
- `docs/reports/diagnostics/regression/residual_slices.csv` (`dimension,slice,n,mae,bias`)
- `docs/reports/diagnostics/regression/cv_folds.csv` (`fold,model,train_rmse,val_rmse,val_mae`)

## Optional hosted deployment (Vercel)

```powershell
.\.venv\Scripts\python.exe scripts\prepare_vercel.py
vercel deploy --cwd deploy/vercel --prod
```

Hosted mode (`HOTEL_BOOKING_HOSTED=1`) serves only the UI, curated reports, and aggregate `dataset_profile.json` without raw `H2.csv` or local model binaries.
