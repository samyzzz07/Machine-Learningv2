# ADR Regression Experiment Journal

Chronological, append-only record of ADR regression experiments. Canonical full records live under `experiments/<EXP-ID>.json`.

**Status definitions:**
- `reference`: Locked baseline anchor for comparison.
- `completed`: Valid run finished; pending promotion review (not yet accepted).
- `accepted`: Promoted over prior reference/accepted configuration on CV criteria.
- `rejected`: Valid completed run that did not meet promotion criteria.
- `failed`: Run aborted with an error before producing valid metrics.

---

## EXP-0001 — baseline_comparison (`reference`)

- **Provenance:** `Recovered from existing artifacts` (`recovered_from_artifacts`)
- **Experiment Timestamp:** `2026-12-01T20:55:33`
- **Logged At:** `2026-12-01T23:05:32`
- **Status:** `reference`
- **Decision:** Register as locked Version 1 reference baseline (no model selection yet)
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0001.json`

### Hypothesis & Context
- **Hypothesis:** Establish an untuned 5-fold CV baseline across six representative regressor families using Version 1 leakage-free preprocessing on the cleaned City Hotel (H2) dataset.
- **Reasoning:** All trained baseline models outperformed DummyRegressor on 5-fold training CV; RandomForestRegressor achieved the lowest untuned CV RMSE (18.7108 ± 0.2840, MAE 10.6307 ± 0.1769, R² 0.8019 ± 0.0089) compared to DummyRegressor (42.0600 ± 0.3730). Held-out test set remains untouched; future preprocessing and tuning experiments will be compared directly against this reference.
- **Changes:**
  - Initial Version 1 baseline reference (no changes relative to Version 1 defaults).
- **Fixed Conditions:**
  - Target: ADR (original ADR units).
  - Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).
  - Split: 80/20 stratified on ADR == 0 (seed=42); held-out 10,610 test rows untouched.
  - Validation: 5-fold KFold(shuffle=True, random_state=42) on 42,440 training rows.
  - Preprocessing fitted strictly inside each CV fold; no hyperparameter tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"defaults": {"min_frequency": 10, "scale_numeric": false}, "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "module": "models/shared/preprocessing/regression.py", "n_input_features": 19, "version": "v1"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "KFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=06f412e`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=None`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| RandomForestRegressor | 18.7108 ± 0.2840 | 10.6307 ± 0.1769 | 0.8019 ± 0.0089 | 93.52 | 469.09 |
| GradientBoostingRegressor | 21.9081 ± 0.1408 | 15.1732 ± 0.1819 | 0.7285 ± 0.0076 | 7.66 | 39.11 |
| Ridge | 22.5565 ± 0.2243 | 15.2850 ± 0.1980 | 0.7121 ± 0.0093 | 0.63 | 3.53 |
| LinearRegression | 22.5596 ± 0.2229 | 15.2875 ± 0.1973 | 0.7121 ± 0.0093 | 0.68 | 3.80 |
| DecisionTreeRegressor | 24.3874 ± 0.4091 | 13.0067 ± 0.1566 | 0.6635 ± 0.0138 | 4.90 | 24.90 |
| DummyRegressor | 42.0600 ± 0.3730 | 31.8702 ± 0.2603 | -0.0004 ± 0.0004 | 0.41 | 2.58 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_json:** `outputs/results/regression/baseline_v1_cv_results.json`
- **results_csv:** `outputs/results/regression/baseline_v1_cv_results.csv`
- **comparison_md:** `outputs/results/regression/baseline_v1_comparison.md`
- **figures:**
  - `outputs/results/regression/figures/cv_mae_comparison.pdf`
  - `outputs/results/regression/figures/cv_mae_comparison.png`
  - `outputs/results/regression/figures/cv_r2_comparison.pdf`
  - `outputs/results/regression/figures/cv_r2_comparison.png`
  - `outputs/results/regression/figures/cv_rmse_comparison.pdf`
  - `outputs/results/regression/figures/cv_rmse_comparison.png`
  - `outputs/results/regression/figures/fit_time_comparison.pdf`
  - `outputs/results/regression/figures/fit_time_comparison.png`

---
