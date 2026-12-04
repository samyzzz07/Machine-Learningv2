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
## EXP-0002 — preprocessing (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-02T01:00:06`
- **Logged At:** `2026-12-02T01:00:06`
- **Status:** `completed`
- **Decision:** Completed; pending human review before accepting or rejecting
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0002.json`

### Hypothesis & Context
- **Hypothesis:** Adding LogLeadTime = log1p(LeadTime) alongside the unmodified LeadTime feature may help linear models capture diminishing marginal rate changes at long lead times and improve 5-fold CV RMSE relative to EXP-0001.
- **Reasoning:** 5-fold training CV completed with LogLeadTime added alongside unmodified V1 features: RandomForestRegressor: RMSE 18.7146 ± 0.2646 (Δ=+0.0038 vs V1), MAE 10.6351 (Δ=+0.0044), R² 0.8018 (Δ=-0.0001); LinearRegression: RMSE 22.4554 ± 0.2478 (Δ=-0.1042 vs V1), MAE 15.1213 (Δ=-0.1662), R² 0.7147 (Δ=+0.0026). Marked 'completed' pending review against promotion criteria; held-out test set remains untouched.
- **Changes:**
  - Added experimental preprocessing branch log_lead_time__LogLeadTime = log1p(LeadTime) after training-fold median imputation and explicit LeadTime >= 0 validation.
  - Preserved original LeadTime and all other V1 features and defaults unchanged.
  - Evaluated LinearRegression and RandomForestRegressor with exact EXP-0001 settings.
- **Fixed Conditions:**
  - Target: ADR (original ADR units).
  - Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).
  - Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).
  - Validation: 5-fold KFold(shuffle=True, random_state=42) on training split only.
  - Preprocessing fitted strictly inside each CV fold; no hyperparameter tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"base_version": "v1", "defaults": {"min_frequency": 10, "scale_numeric": false}, "derived_features_added": ["log_lead_time__LogLeadTime (log1p(LeadTime))"], "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "module": "src/hotel_booking/regression/exp_0002_log_lead_time.py", "n_input_features": 19, "non_negative_validation": true, "version": "v1_plus_log_lead_time"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "KFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.15.2`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| RandomForestRegressor | 18.7146 ± 0.2646 | 10.6351 ± 0.1690 | 0.8018 ± 0.0085 | 115.76 | 580.80 |
| LinearRegression | 22.4554 ± 0.2478 | 15.1213 ± 0.1908 | 0.7147 ± 0.0098 | 0.78 | 4.34 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0002/exp_0002_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0002/exp_0002_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0002/exp_0002_comparison.md`

---
## EXP-0003 — model_comparison (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-02T13:32:41`
- **Logged At:** `2026-12-02T13:32:41`
- **Status:** `completed`
- **Decision:** Completed; pending human review before model selection or tuning
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0003.json`

### Hypothesis & Context
- **Hypothesis:** An untuned XGBRegressor (tree_method='hist') natively consuming V1 sparse features will outperform default GradientBoostingRegressor on 5-fold CV RMSE and provide a much faster boosting challenger to RandomForestRegressor.
- **Reasoning:** Untuned XGBRegressor (xgboost==3.4.1) achieved 5-fold CV RMSE 18.0655 ± 0.1790, MAE 11.4837 ± 0.1231, R² 0.8153 ± 0.0066 in 3.15s/fold (17.03s total) (vs RandomForestRegressor: ΔRMSE=-0.6453, ΔMAE=+0.8530, ΔR²=+0.0135; vs GradientBoostingRegressor: ΔRMSE=-3.8426, ΔMAE=-3.6895, ΔR²=+0.0869). Marked 'completed' pending review; no hyperparameters tuned and held-out test set untouched.
- **Changes:**
  - Added xgboost==3.4.1 (declared as xgboost>=3.0 in pyproject.toml).
  - Evaluated untuned XGBRegressor(objective='reg:squarederror', tree_method='hist', random_state=42, n_jobs=-1) on locked V1 preprocessing.
- **Fixed Conditions:**
  - Target: ADR (original ADR units).
  - Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).
  - Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).
  - Preprocessing: Locked Version 1 defaults (scale_numeric=False, min_frequency=10), fitted strictly inside each CV fold.
  - Validation: 5-fold KFold(shuffle=True, random_state=42) on training split only; no hyperparameter tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"defaults": {"min_frequency": 10, "scale_numeric": false}, "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "module": "models/shared/preprocessing/regression.py", "n_input_features": 19, "version": "v1"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "KFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.15.2`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| XGBRegressor | 18.0655 ± 0.1790 | 11.4837 ± 0.1231 | 0.8153 ± 0.0066 | 3.15 | 17.03 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0003/exp_0003_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0003/exp_0003_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0003/exp_0003_comparison.md`

---
## EXP-0004 — preprocessing (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-02T13:42:48`
- **Logged At:** `2026-12-02T13:42:48`
- **Status:** `completed`
- **Decision:** Completed; pending human review before accepting or rejecting
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0004.json`

### Hypothesis & Context
- **Hypothesis:** Standardizing the 9 numeric features inside each CV fold may improve Ridge regression CV RMSE by equalizing L2 regularization across disparate numeric scales, while leaving LinearRegression (control) predictions essentially unchanged.
- **Reasoning:** Controlled 5-fold training CV comparison of scale_numeric=False vs scale_numeric=True on V1 preprocessing (one-hot categoricals unscaled): Ridge: RMSE 22.5565 -> 22.5554 (Δ=-0.0011), MAE Δ=-0.0012, R² Δ=+0.0000; LinearRegression: RMSE 22.5596 -> 22.5578 (Δ=-0.0018), MAE Δ=-0.0017, R² Δ=+0.0000. Status kept 'completed' pending review; held-out test set remains untouched.
- **Changes:**
  - Enabled existing V1 parameter build_preprocessor(scale_numeric=True), applying StandardScaler after median imputation on the 9 numeric features only while keeping one-hot encoded categorical features unscaled.
  - Evaluated Ridge and LinearRegression under both scale_numeric=False (reference) and scale_numeric=True with identical untuned hyperparameters.
- **Fixed Conditions:**
  - Target: ADR (original ADR units).
  - Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).
  - Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).
  - Preprocessing base: Locked V1 (min_frequency=10, 19 input features); shared regression.py unmodified.
  - Validation: 5-fold KFold(shuffle=True, random_state=42) on training split only; StandardScaler fitted strictly inside each training fold.
  - No hyperparameter tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"base_version": "v1", "categorical_features_scaled": false, "conditions_compared": [{"min_frequency": 10, "scale_numeric": false}, {"min_frequency": 10, "scale_numeric": true}], "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "module": "models/shared/preprocessing/regression.py", "n_input_features": 19, "scaled_features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled"], "version": "v1_numeric_scaling_comparison"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "KFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.15.2`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| Ridge (scale_numeric=False) | 22.5565 ± 0.2243 | 15.2850 ± 0.1980 | 0.7121 ± 0.0093 | 1.60 | 9.10 |
| Ridge (scale_numeric=True) | 22.5554 ± 0.2245 | 15.2838 ± 0.1982 | 0.7122 ± 0.0093 | 1.97 | 10.82 |
| LinearRegression (scale_numeric=False) | 22.5596 ± 0.2229 | 15.2875 ± 0.1973 | 0.7121 ± 0.0093 | 1.67 | 9.28 |
| LinearRegression (scale_numeric=True) | 22.5578 ± 0.2229 | 15.2859 ± 0.1980 | 0.7121 ± 0.0093 | 2.18 | 11.84 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0004/exp_0004_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0004/exp_0004_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0004/exp_0004_comparison.md`

---
## EXP-0005 — preprocessing (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-02T14:09:54`
- **Logged At:** `2026-12-02T14:09:54`
- **Status:** `completed`
- **Decision:** Completed; pending human review before accepting or rejecting
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0005.json`

### Hypothesis & Context
- **Hypothesis:** Adding TotalNights = StaysInWeekendNights + StaysInWeekNights and TotalGuests = Adults + Children + Babies may improve tree-model CV RMSE by allowing direct axis-aligned splits on total stay duration and party size.
- **Reasoning:** Within-model 5-fold training CV comparison of V1 vs V1 + (TotalNights, TotalGuests): XGBRegressor: RMSE 18.0655 -> 17.8189 (Δ=-0.2466, -1.36%), ΔMAE=-0.0947, ΔR²=+0.0050; RandomForestRegressor: RMSE 18.7108 -> 18.0492 (Δ=-0.6615, -3.54%), ΔMAE=-0.2734, ΔR²=+0.0138. Marked 'completed' pending human review; held-out test set remains untouched.
- **Changes:**
  - Added isolated EXP-0005 preprocessor appending derived__TotalNights and derived__TotalGuests after fold-median imputation of the 5 component columns.
  - Preserved all 19 original V1 features and defaults unchanged.
  - Compared XGBRegressor and RandomForestRegressor each against its own V1 reference using identical untuned hyperparameters.
- **Fixed Conditions:**
  - Target: ADR (original ADR units).
  - Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows).
  - Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).
  - Base preprocessing: Locked V1 defaults (scale_numeric=False, min_frequency=10); shared regression.py unmodified.
  - Validation: 5-fold KFold(shuffle=True, random_state=42) on training split only; all preprocessing fitted inside each CV fold.
  - No hyperparameter tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"base_version": "v1", "defaults": {"min_frequency": 10, "scale_numeric": false}, "derived_features_added": {"derived__TotalGuests": "Adults + Children + Babies", "derived__TotalNights": "StaysInWeekendNights + StaysInWeekNights"}, "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "imputation_order": "fold_median_imputation_before_summation", "module": "src/hotel_booking/regression/exp_0005_derived_features.py", "n_input_features": 19, "source_columns_preserved": true, "version": "v1_plus_derived_totals"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "KFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.15.2`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| XGBRegressor (V1) | 18.0655 ± 0.1790 | 11.4837 ± 0.1231 | 0.8153 ± 0.0066 | 1.42 | 7.65 |
| XGBRegressor (V1 + Derived) | 17.8189 ± 0.1744 | 11.3890 ± 0.1381 | 0.8203 ± 0.0061 | 1.39 | 7.52 |
| RandomForestRegressor (V1) | 18.7108 ± 0.2840 | 10.6307 ± 0.1769 | 0.8019 ± 0.0089 | 84.46 | 423.40 |
| RandomForestRegressor (V1 + Derived) | 18.0492 ± 0.1646 | 10.3574 ± 0.1562 | 0.8157 ± 0.0062 | 102.77 | 514.94 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0005/exp_0005_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0005/exp_0005_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0005/exp_0005_comparison.md`

---
## EXP-0006 — model_comparison (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-02T15:00:37`
- **Logged At:** `2026-12-02T15:00:37`
- **Status:** `completed`
- **Decision:** Completed; pending human review of protocol comparison and shortlist
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0006.json`

### Hypothesis & Context
- **Hypothesis:** Grouping 5-fold CV by exact 19-feature V1 profile will reveal how much ordinary KFold RMSE/MAE relies on memorizing repeated booking profiles (especially for unpruned RandomForestRegressor) and test whether EXP-0005's TotalNights and TotalGuests gains persist on strictly unseen feature profiles.
- **Reasoning:** 5-fold GroupKFold (zero exact 19-feature profile overlap across train/val) completed on training rows only: XGBRegressor (V1): GroupKFold RMSE=18.0452 (Δ=-0.0203 vs KFold), MAE=11.4937 (Δ=+0.0100); XGBRegressor (V1 + Derived): GroupKFold RMSE=17.9356 (Δ=+0.1166 vs KFold), MAE=11.4379 (Δ=+0.0489); RandomForestRegressor (V1): GroupKFold RMSE=19.1309 (Δ=+0.4201 vs KFold), MAE=10.9519 (Δ=+0.3212); RandomForestRegressor (V1 + Derived): GroupKFold RMSE=18.3918 (Δ=+0.3425 vs KFold), MAE=10.6618 (Δ=+0.3045); Ridge (V1): GroupKFold RMSE=22.5663 (Δ=+0.0098 vs KFold), MAE=15.3119 (Δ=+0.0269). Protocol comparison reflects unseen-profile generalization vs mixed-profile KFold. Status kept 'completed' pending review; held-out test set remains untouched.
- **Changes:**
  - Replaced shuffled row-level KFold with GroupKFold(n_splits=5, shuffle=True, random_state=42) grouped by exact canonical 19-feature V1 profile (excluding ADR and unaffected by derived features).
  - Evaluated 5 configurations (XGBRegressor V1 & V1+Derived, RandomForestRegressor V1 & V1+Derived, Ridge V1) on identical pre-verified grouped folds.
  - Compared grouped CV against already-saved ordinary KFold metrics without modifying or rerunning prior baseline experiments.
- **Fixed Conditions:**
  - Target: ADR (original ADR units).
  - Dataset: data/processed/H2_cleaned.csv (53,050 deduplicated rows; no rows deleted).
  - Split: Reused locked 80/20 split (train=42,440, test=10,610 untouched, seed=42).
  - Preprocessing: Locked V1 (models/shared/preprocessing/regression.py) and isolated EXP-0005 derived-feature pipeline fitted strictly inside each training fold.
  - No hyperparameter tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"defaults": {"min_frequency": 10, "scale_numeric": false}, "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py", "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "grouping_method": "collision_free_canonical_tuple_over_19_v1_features", "n_input_features": 19, "v1_module": "models/shared/preprocessing/regression.py", "version": "v1_and_v1_plus_derived_totals"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"fold_verification": {"derived_features_excluded_from_group_key": true, "exact_single_validation_coverage_verified": true, "fold_assignment_digest": "939b68677866cd41", "folds": [{"fold": 1, "n_train_groups": 32008, "n_train_rows": 33944, "n_val_groups": 8003, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "a3a79ad478b6ef77"}, {"fold": 2, "n_train_groups": 32009, "n_train_rows": 33967, "n_val_groups": 8002, "n_val_rows": 8473, "overlapping_groups": 0, "val_indices_sha256_prefix": "571db7eca2151d06"}, {"fold": 3, "n_train_groups": 32009, "n_train_rows": 33974, "n_val_groups": 8002, "n_val_rows": 8466, "overlapping_groups": 0, "val_indices_sha256_prefix": "359e2c4839f6b14d"}, {"fold": 4, "n_train_groups": 32009, "n_train_rows": 33944, "n_val_groups": 8002, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "7d265e7e35e7fce8"}, {"fold": 5, "n_train_groups": 32009, "n_train_rows": 33931, "n_val_groups": 8002, "n_val_rows": 8509, "overlapping_groups": 0, "val_indices_sha256_prefix": "e43fbab6d58f5133"}], "group_key": "exact_19_approved_v1_features_canonical_tuple", "identical_folds_shared_across_all_configs": true, "n_duplicate_feature_groups": 1897, "n_rows_in_duplicate_groups": 4326, "n_splits": 5, "n_train_rows": 42440, "n_unique_groups": 40011, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "target_excluded_from_group_key": true, "zero_group_overlap_verified": true}, "hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.15.2`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| XGBRegressor (V1) | 18.0452 ± 0.5884 | 11.4937 ± 0.1860 | 0.8157 ± 0.0107 | 1.40 | 7.54 |
| XGBRegressor (V1 + Derived) | 17.9356 ± 0.4988 | 11.4379 ± 0.1098 | 0.8180 ± 0.0085 | 1.44 | 7.76 |
| RandomForestRegressor (V1) | 19.1309 ± 0.8682 | 10.9519 ± 0.1413 | 0.7928 ± 0.0160 | 152.33 | 769.75 |
| RandomForestRegressor (V1 + Derived) | 18.3918 ± 0.8106 | 10.6618 ± 0.1521 | 0.8085 ± 0.0149 | 128.91 | 646.69 |
| Ridge (V1) | 22.5663 ± 0.5856 | 15.3119 ± 0.2268 | 0.7119 ± 0.0130 | 1.17 | 6.60 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0006/exp_0006_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0006/exp_0006_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0006/exp_0006_comparison.md`

---
## EXP-0007 — data_cleaning (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-02T15:35:22`
- **Logged At:** `2026-12-02T15:35:22`
- **Status:** `completed`
- **Decision:** Completed; pending human review of ADR-zero trade-offs
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0007.json`

### Hypothesis & Context
- **Hypothesis:** Excluding ADR == 0 rows from training folds only may reduce error on positive-ADR bookings, while degrading accuracy on zero-ADR bookings and revealing whether the net trade-off improves or worsens overall validation RMSE/MAE/MSE/R².
- **Reasoning:** 5-fold GroupKFold ADR-zero sensitivity analysis completed on identical complete validation folds: XGBRegressor (positive_adr_train - all_train): all_val ΔRMSE=+2.9472, ADR>0 ΔRMSE=-0.0682, ADR=0 ΔRMSE=+48.2489; RandomForestRegressor (positive_adr_train - all_train): all_val ΔRMSE=+3.2208, ADR>0 ΔRMSE=-0.2900, ADR=0 ΔRMSE=+52.9750. Marked 'completed' pending human review; held-out test set untouched.
- **Changes:**
  - Compared training on all fold training rows (all_train) vs. excluding ADR == 0 rows strictly from each fold's training partition (positive_adr_train).
  - Evaluated both conditions on identical complete 5-fold GroupKFold validation folds (all_val, positive_adr_val, zero_adr_val) for XGBRegressor and RandomForestRegressor using V1 + Derived (TotalNights, TotalGuests).
- **Fixed Conditions:**
  - Target: ADR (original ADR units; MSE in squared ADR units).
  - Dataset: data/processed/H2_cleaned.csv (53,050 rows; source dataset unmodified).
  - Split: Locked 80/20 split (train=42440, train ADR==0=758, test=10610 untouched, seed=42).
  - Validation: Identical 5-fold GroupKFold(n_splits=5, shuffle=True, random_state=42) from EXP-0006 grouped by exact 19 V1 features (excluding ADR and derived features).
  - All preprocessing fitted strictly inside each fold's training partition; no tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"adr_zero_handling": {"all_train": "retain all ADR == 0 rows in training and validation folds", "positive_adr_train": "exclude ADR == 0 rows from training fold only; validation fold untouched", "source_dataset_modified": false, "zero_adr_r2_limitation": "R\u00b2 is mathematically undefined (SS_tot == 0) on the ADR == 0 validation subset and is recorded as null rather than a misleading finite number."}, "defaults": {"min_frequency": 10, "scale_numeric": false}, "derived_features": ["TotalNights", "TotalGuests"], "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py", "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "n_input_features": 19, "v1_module": "models/shared/preprocessing/regression.py", "version": "v1_plus_derived_totals"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "n_train_zero_adr": 758, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"fold_verification": {"derived_features_excluded_from_group_key": true, "exact_single_validation_coverage_verified": true, "fold_assignment_digest": "939b68677866cd41", "folds": [{"fold": 1, "n_train_groups": 32008, "n_train_rows": 33944, "n_val_groups": 8003, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "a3a79ad478b6ef77"}, {"fold": 2, "n_train_groups": 32009, "n_train_rows": 33967, "n_val_groups": 8002, "n_val_rows": 8473, "overlapping_groups": 0, "val_indices_sha256_prefix": "571db7eca2151d06"}, {"fold": 3, "n_train_groups": 32009, "n_train_rows": 33974, "n_val_groups": 8002, "n_val_rows": 8466, "overlapping_groups": 0, "val_indices_sha256_prefix": "359e2c4839f6b14d"}, {"fold": 4, "n_train_groups": 32009, "n_train_rows": 33944, "n_val_groups": 8002, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "7d265e7e35e7fce8"}, {"fold": 5, "n_train_groups": 32009, "n_train_rows": 33931, "n_val_groups": 8002, "n_val_rows": 8509, "overlapping_groups": 0, "val_indices_sha256_prefix": "e43fbab6d58f5133"}], "group_key": "exact_19_approved_v1_features_canonical_tuple", "identical_folds_shared_across_all_configs": true, "n_duplicate_feature_groups": 1897, "n_rows_in_duplicate_groups": 4326, "n_splits": 5, "n_train_rows": 42440, "n_unique_groups": 40011, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "target_excluded_from_group_key": true, "zero_group_overlap_verified": true}, "hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.15.2`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| XGBRegressor (V1 + Derived, all_train) | 17.9356 ± 0.4988 | 11.4379 ± 0.1098 | 0.8180 ± 0.0085 | 1.90 | 10.28 |
| XGBRegressor (V1 + Derived, positive_adr_train) | 20.8827 ± 0.7771 | 12.3130 ± 0.1933 | 0.7533 ± 0.0149 | 2.34 | 12.64 |
| RandomForestRegressor (V1 + Derived, all_train) | 18.3918 ± 0.8106 | 10.6618 ± 0.1521 | 0.8085 ± 0.0149 | 130.34 | 655.06 |
| RandomForestRegressor (V1 + Derived, positive_adr_train) | 21.6126 ± 0.6297 | 11.6868 ± 0.1314 | 0.7358 ± 0.0112 | 104.98 | 526.88 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0007/exp_0007_cv_results.csv`
- **subset_metrics_csv:** `outputs/results/regression/exp_0007/exp_0007_subset_metrics.csv`
- **results_json:** `outputs/results/regression/exp_0007/exp_0007_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0007/exp_0007_comparison.md`

---
## EXP-0008 — preprocessing (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-02T16:07:28`
- **Logged At:** `2026-12-02T16:07:28`
- **Status:** `completed`
- **Decision:** Completed; pending human review before accepting or rejecting
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0008.json`

### Hypothesis & Context
- **Hypothesis:** Training tree models on log1p(ADR) and inverse-transforming predictions via expm1 may reduce typical absolute error (MAE) by stabilizing right-skewed variance, while potentially trading off original-scale RMSE due to Jensen's inequality and the gap between log1p(0)=0 and paid ADR rates.
- **Reasoning:** 5-fold GroupKFold target log1p/expm1 sensitivity completed on original ADR scale (ADR == 0 rows retained, predictions unclipped): XGBRegressor (log1p - original): ΔRMSE=+1.4215 (+7.93%, 0/5 folds improved), ΔMAE=+0.7707 (+6.74%), ΔMSE=+52.88, ΔR²=-0.0300; RandomForestRegressor (log1p - original): ΔRMSE=+0.8657 (+4.71%, 0/5 folds improved), ΔMAE=+0.3852 (+3.61%), ΔMSE=+32.43, ΔR²=-0.0184. Marked 'completed' pending review; held-out test set untouched.
- **Changes:**
  - Compared original ADR target vs. training-only log1p(ADR) target with expm1 inverse transformation (unclipped) prior to original-scale metric evaluation.
  - Evaluated XGBRegressor and RandomForestRegressor with V1 + Derived features (TotalNights, TotalGuests) on the exact EXP-0006 5-fold GroupKFold splits.
- **Fixed Conditions:**
  - Target: ADR (all evaluation metrics on original ADR units; MSE in ADR²).
  - Dataset: data/processed/H2_cleaned.csv (53,050 rows; ADR == 0 rows retained).
  - Split: Locked 80/20 split (train=42440, train ADR==0=758, test=10610 untouched, seed=42).
  - Validation: Identical EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, random_state=42) grouped by exact 19 V1 features.
  - Preprocessing fitted strictly inside each fold; no hyperparameter tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"defaults": {"min_frequency": 10, "scale_numeric": false}, "derived_features": ["TotalNights", "TotalGuests"], "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py", "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "n_input_features": 19, "target_transform": {"forward": "numpy.log1p (applied strictly to training fold target)", "inverse": "numpy.expm1 (applied to validation predictions before scoring)", "prediction_clipping": false, "validation_checks": "finite and >= 0 before log1p; finite after expm1", "zero_adr_rows_retained": true}, "v1_module": "models/shared/preprocessing/regression.py", "version": "v1_plus_derived_totals_target_log1p_comparison"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "n_train_zero_adr": 758, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"fold_verification": {"derived_features_excluded_from_group_key": true, "exact_single_validation_coverage_verified": true, "fold_assignment_digest": "939b68677866cd41", "folds": [{"fold": 1, "n_train_groups": 32008, "n_train_rows": 33944, "n_val_groups": 8003, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "a3a79ad478b6ef77"}, {"fold": 2, "n_train_groups": 32009, "n_train_rows": 33967, "n_val_groups": 8002, "n_val_rows": 8473, "overlapping_groups": 0, "val_indices_sha256_prefix": "571db7eca2151d06"}, {"fold": 3, "n_train_groups": 32009, "n_train_rows": 33974, "n_val_groups": 8002, "n_val_rows": 8466, "overlapping_groups": 0, "val_indices_sha256_prefix": "359e2c4839f6b14d"}, {"fold": 4, "n_train_groups": 32009, "n_train_rows": 33944, "n_val_groups": 8002, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "7d265e7e35e7fce8"}, {"fold": 5, "n_train_groups": 32009, "n_train_rows": 33931, "n_val_groups": 8002, "n_val_rows": 8509, "overlapping_groups": 0, "val_indices_sha256_prefix": "e43fbab6d58f5133"}], "group_key": "exact_19_approved_v1_features_canonical_tuple", "identical_folds_shared_across_all_configs": true, "n_duplicate_feature_groups": 1897, "n_rows_in_duplicate_groups": 4326, "n_splits": 5, "n_train_rows": 42440, "n_unique_groups": 40011, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "target_excluded_from_group_key": true, "zero_group_overlap_verified": true}, "hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.15.2`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| XGBRegressor (V1 + Derived, original_target) | 17.9356 ± 0.4988 | 11.4379 ± 0.1098 | 0.8180 ± 0.0085 | 2.30 | 12.45 |
| XGBRegressor (V1 + Derived, log1p_target) | 19.3570 ± 0.3468 | 12.2086 ± 0.1401 | 0.7880 ± 0.0074 | 2.85 | 15.27 |
| RandomForestRegressor (V1 + Derived, original_target) | 18.3918 ± 0.8106 | 10.6618 ± 0.1521 | 0.8085 ± 0.0149 | 106.35 | 533.24 |
| RandomForestRegressor (V1 + Derived, log1p_target) | 19.2574 ± 0.7026 | 11.0470 ± 0.1781 | 0.7901 ± 0.0134 | 113.28 | 567.87 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0008/exp_0008_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0008/exp_0008_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0008/exp_0008_comparison.md`

---
## EXP-0009 — preprocessing (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-02T20:03:28`
- **Logged At:** `2026-12-02T20:03:28`
- **Status:** `completed`
- **Decision:** Completed; pending human review before accepting or rejecting
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0009.json`

### Hypothesis & Context
- **Hypothesis:** Adding booking-time calendar features derived from arrival date (ArrivalDateWeekNumber, ArrivalDateDayOfMonth, ArrivalDayOfWeek) will capture intra-month seasonality and day-of-week pricing patterns, improving CV RMSE and MAE for XGBRegressor and RandomForestRegressor on fixed EXP-0006 grouped folds.
- **Reasoning:** 5-fold GroupKFold calendar-feature sensitivity completed on fixed EXP-0006 folds (ArrivalDateWeekNumber, ArrivalDateDayOfMonth, ArrivalDayOfWeek): XGBRegressor (+Calendar - Baseline): ΔRMSE=-1.1542 (-6.44%, 5/5 folds improved), ΔMAE=-1.0417 (-9.11%), ΔMSE=-39.98, ΔR²=+0.0226; RandomForestRegressor (+Calendar - Baseline): ΔRMSE=-1.4588 (-7.93%, 5/5 folds improved), ΔMAE=-1.4698 (-13.79%), ΔMSE=-51.37, ΔR²=+0.0291. Marked 'completed' pending review; held-out test set untouched.
- **Changes:**
  - Added isolated EXP-0009 preprocessor extending EXP-0005 (V1 + TotalNights/TotalGuests) with ArrivalDateWeekNumber (SQL Server DATEPART(wk) formula, 100% match to raw H2.csv), ArrivalDateDayOfMonth (1..31), and one-hot ArrivalDayOfWeek (Monday..Sunday).
  - Compared V1 + Derived vs. V1 + Derived + Calendar for XGBRegressor and RandomForestRegressor on the exact fixed EXP-0006 5-fold GroupKFold splits.
- **Fixed Conditions:**
  - Target: ADR (original ADR units; MSE in ADR²; ADR == 0 rows retained).
  - Dataset: data/processed/H2_cleaned.csv (53,050 rows; unmodified).
  - Split: Locked 80/20 split (train=42440, test=10610 untouched, seed=42).
  - Validation: Exact EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, random_state=42) grouped strictly by the 19 V1 features (groups not redefined).
  - Shared models/shared/preprocessing/regression.py unmodified; no hyperparameter tuning.

### Protocol & Preprocessing
- **Preprocessing:** `{"base_version": "v1_plus_derived_totals", "calendar_features_added": {"cal_dow__ArrivalDayOfWeek": "date.dt.day_name() one-hot encoded (7 days)", "cal_num__ArrivalDateDayOfMonth": "date.dt.day (1..31)", "cal_num__ArrivalDateWeekNumber": "SQL Server DATEPART(wk, date): strftime('%U') + (0 if Jan 1 is Sun else 1), verified 100.0% match to raw H2.csv ArrivalDateWeekNumber"}, "calendar_module": "src/hotel_booking/regression/exp_0009_calendar_features.py", "defaults": {"min_frequency": 10, "scale_numeric": false}, "derived_features": ["TotalNights", "TotalGuests"], "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py", "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "n_input_features": 19, "v1_module": "models/shared/preprocessing/regression.py", "version": "v1_plus_derived_totals_plus_calendar"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"fold_verification": {"derived_features_excluded_from_group_key": true, "exact_single_validation_coverage_verified": true, "fold_assignment_digest": "939b68677866cd41", "folds": [{"fold": 1, "n_train_groups": 32008, "n_train_rows": 33944, "n_val_groups": 8003, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "a3a79ad478b6ef77"}, {"fold": 2, "n_train_groups": 32009, "n_train_rows": 33967, "n_val_groups": 8002, "n_val_rows": 8473, "overlapping_groups": 0, "val_indices_sha256_prefix": "571db7eca2151d06"}, {"fold": 3, "n_train_groups": 32009, "n_train_rows": 33974, "n_val_groups": 8002, "n_val_rows": 8466, "overlapping_groups": 0, "val_indices_sha256_prefix": "359e2c4839f6b14d"}, {"fold": 4, "n_train_groups": 32009, "n_train_rows": 33944, "n_val_groups": 8002, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "7d265e7e35e7fce8"}, {"fold": 5, "n_train_groups": 32009, "n_train_rows": 33931, "n_val_groups": 8002, "n_val_rows": 8509, "overlapping_groups": 0, "val_indices_sha256_prefix": "e43fbab6d58f5133"}], "group_key": "exact_19_approved_v1_features_canonical_tuple", "identical_folds_shared_across_all_configs": true, "n_duplicate_feature_groups": 1897, "n_rows_in_duplicate_groups": 4326, "n_splits": 5, "n_train_rows": 42440, "n_unique_groups": 40011, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "target_excluded_from_group_key": true, "zero_group_overlap_verified": true}, "hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.15.2`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| XGBRegressor (V1 + Derived) | 17.9356 ± 0.4988 | 11.4379 ± 0.1098 | 0.8180 ± 0.0085 | 3.50 | 18.86 |
| XGBRegressor (V1 + Derived + Calendar) | 16.7814 ± 0.5827 | 10.3962 ± 0.2187 | 0.8406 ± 0.0102 | 4.35 | 24.64 |
| RandomForestRegressor (V1 + Derived) | 18.3918 ± 0.8106 | 10.6618 ± 0.1521 | 0.8085 ± 0.0149 | 235.12 | 1178.73 |
| RandomForestRegressor (V1 + Derived + Calendar) | 16.9329 ± 0.9050 | 9.1921 ± 0.1716 | 0.8376 ± 0.0157 | 1809.56 | 9052.23 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0009/exp_0009_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0009/exp_0009_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0009/exp_0009_comparison.md`

---
## EXP-0010 — model_comparison (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-03T17:49:04`
- **Logged At:** `2026-12-03T17:49:04`
- **Status:** `completed`
- **Decision:** Completed; pending human review before accepting or tuning
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0010.json`

### Hypothesis & Context
- **Hypothesis:** Tree-boosting models with native categorical handling (CatBoostRegressor, LGBMRegressor, and HistGradientBoostingRegressor) may outperform sparse one-hot encoded XGBRegressor and RandomForestRegressor on the 24-feature V1 + Derived + Calendar booking feature set under strict 5-fold GroupKFold CV.
- **Reasoning:** 5-fold GroupKFold model comparison completed on identical V1+Derived+Calendar features (fold digest 939b68677866cd41): CatBoostRegressor: RMSE=16.5346±0.5988, MAE=10.2144, R²=0.8452; HistGradientBoostingRegressor: RMSE=16.7580±0.7123, MAE=10.3630, R²=0.8410; XGBRegressor: RMSE=16.7814±0.5827, MAE=10.3962, R²=0.8406; LGBMRegressor: RMSE=16.8294±0.6797, MAE=10.3974, R²=0.8396; RandomForestRegressor: RMSE=16.9329±0.9050, MAE=9.1921, R²=0.8376. Best RMSE: CatBoostRegressor (16.5346); Best MAE: RandomForestRegressor (9.1921). Marked 'completed' pending human review; held-out test set untouched.
- **Changes:**
  - Added controlled 5-model comparison evaluating XGBRegressor, RandomForestRegressor, CatBoostRegressor, LGBMRegressor, and HistGradientBoostingRegressor on the exact same 24 logical features (19 V1 + TotalNights/TotalGuests + 3 EXP-0009 calendar).
  - Implemented fold-local native categorical preprocessors for CatBoost, LightGBM (unseen validation categories masked to pd.NA before CategoricalDtype cast), and HistGradientBoostingRegressor (OrdinalEncoder with min_frequency=10 on Country/Agent + native categorical_features splits, early_stopping=False).
  - Reused EXP-0009 sparse OHE preprocessor and exact estimators for XGBoost and Random Forest references.
- **Fixed Conditions:**
  - Target: ADR (original ADR units; MSE in ADR²; ADR == 0 rows retained; no target log transform).
  - Dataset: data/processed/H2_cleaned.csv (53,050 rows; unmodified).
  - Split: Locked 80/20 split (train=42440, test=10610 untouched, seed=42).
  - Validation: Exact EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, random_state=42) grouped strictly by the 19 V1 features (digest=939b68677866cd41; groups not redefined).
  - Shared models/shared/preprocessing/regression.py unmodified; no hyperparameter tuning, no PCA, no ensembling.

### Protocol & Preprocessing
- **Preprocessing:** `{"calendar_module": "src/hotel_booking/regression/exp_0009_calendar_features.py", "categorical_features": ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType", "ArrivalDayOfWeek"], "categorical_handling_by_model": {"CatBoostRegressor": "CatBoost native ordered target statistics on all 11 categorical columns (plain string/object dtype; unseen validation categories handled natively)", "HistGradientBoostingRegressor": "Fold-fitted OrdinalEncoder (min_frequency=10 on Country/Agent, unseen -> np.nan) + native HGBR categorical_features splits (early_stopping=False)", "LGBMRegressor": "LightGBM native pandas CategoricalDtype fitted per training fold (unseen validation categories masked to pd.NA before cast)", "RandomForestRegressor": "EXP-0009 sparse OneHotEncoder (min_frequency=10 on Country/Agent; handle_unknown='ignore' on other 9 categoricals)", "XGBRegressor": "EXP-0009 sparse OneHotEncoder (min_frequency=10 on Country/Agent; handle_unknown='ignore' on other 9 categoricals)"}, "comparison_module": "src/hotel_booking/regression/exp_0010_model_comparison.py", "derived_module": "src/hotel_booking/regression/exp_0005_derived_features.py", "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "logical_feature_count": 24, "n_input_features": 19, "numeric_features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "TotalNights", "TotalGuests"], "v1_module": "models/shared/preprocessing/regression.py", "version": "v1_plus_derived_totals_plus_calendar_model_comparison"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"fold_verification": {"derived_features_excluded_from_group_key": true, "exact_single_validation_coverage_verified": true, "fold_assignment_digest": "939b68677866cd41", "folds": [{"fold": 1, "n_train_groups": 32008, "n_train_rows": 33944, "n_val_groups": 8003, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "a3a79ad478b6ef77"}, {"fold": 2, "n_train_groups": 32009, "n_train_rows": 33967, "n_val_groups": 8002, "n_val_rows": 8473, "overlapping_groups": 0, "val_indices_sha256_prefix": "571db7eca2151d06"}, {"fold": 3, "n_train_groups": 32009, "n_train_rows": 33974, "n_val_groups": 8002, "n_val_rows": 8466, "overlapping_groups": 0, "val_indices_sha256_prefix": "359e2c4839f6b14d"}, {"fold": 4, "n_train_groups": 32009, "n_train_rows": 33944, "n_val_groups": 8002, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "7d265e7e35e7fce8"}, {"fold": 5, "n_train_groups": 32009, "n_train_rows": 33931, "n_val_groups": 8002, "n_val_rows": 8509, "overlapping_groups": 0, "val_indices_sha256_prefix": "e43fbab6d58f5133"}], "group_key": "exact_19_approved_v1_features_canonical_tuple", "identical_folds_shared_across_all_configs": true, "n_duplicate_feature_groups": 1897, "n_rows_in_duplicate_groups": 4326, "n_splits": 5, "n_train_rows": 42440, "n_unique_groups": 40011, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "target_excluded_from_group_key": true, "zero_group_overlap_verified": true}, "hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=3ebd703`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.14.10`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| XGBRegressor (V1 + Derived + Calendar) | 16.7814 ± 0.5827 | 10.3962 ± 0.2187 | 0.8406 ± 0.0102 | 4.71 | 27.63 |
| RandomForestRegressor (V1 + Derived + Calendar) | 16.9329 ± 0.9050 | 9.1921 ± 0.1716 | 0.8376 ± 0.0157 | 527.84 | 2646.41 |
| CatBoostRegressor (V1 + Derived + Calendar) | 16.5346 ± 0.5988 | 10.2144 ± 0.2018 | 0.8452 ± 0.0105 | 181.97 | 913.43 |
| LGBMRegressor (V1 + Derived + Calendar) | 16.8294 ± 0.6797 | 10.3974 ± 0.1822 | 0.8396 ± 0.0120 | 3.21 | 19.03 |
| HistGradientBoostingRegressor (V1 + Derived + Calendar) | 16.7580 ± 0.7123 | 10.3630 ± 0.2094 | 0.8410 ± 0.0127 | 6.01 | 33.66 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0010/exp_0010_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0010/exp_0010_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0010/exp_0010_comparison.md`

---
## EXP-0011 — preprocessing (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-04T03:05:49`
- **Logged At:** `2026-12-04T03:05:49`
- **Status:** `completed`
- **Decision:** Completed; pending human review before pipeline integration
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0011.json`

### Hypothesis & Context
- **Hypothesis:** Encoding ArrivalDateWeekNumber cyclically via sin/cos with period 53 (matching SQL Server DATEPART(wk) weeks 1..53) may capture smooth year-boundary seasonality (week 53 adjacent to week 1) and improve tree-model CV RMSE/MAE either replacing or augmenting raw week number.
- **Reasoning:** 5-fold GroupKFold cyclic week encoding experiment (period=53, fold digest 939b68677866cd41): XGBRegressor: B-A ΔRMSE=+0.0072 (+0.04%, 3/5 folds), ΔMAE=-0.0370 (-0.36%) | C-A ΔRMSE=-0.0195 (-0.12%, 3/5 folds), ΔMAE=-0.0023 (-0.02%); CatBoostRegressor: B-A ΔRMSE=-0.0528 (-0.32%, 5/5 folds), ΔMAE=-0.0588 (-0.58%) | C-A ΔRMSE=-0.0511 (-0.31%, 4/5 folds), ΔMAE=-0.0695 (-0.68%); RandomForestRegressor: B-A ΔRMSE=-0.0241 (-0.14%, 2/5 folds), ΔMAE=-0.0193 (-0.21%) | C-A ΔRMSE=-0.0269 (-0.16%, 2/5 folds), ΔMAE=-0.0305 (-0.33%). Marked 'completed' pending human review; held-out test set untouched.
- **Changes:**
  - Compared three controlled week-encoding conditions (A: baseline raw week; B: replace raw week with ArrivalWeekSin/ArrivalWeekCos; C: keep raw week and add ArrivalWeekSin/ArrivalWeekCos) using theta = 2*pi*(week - 1)/53.
  - Evaluated XGBRegressor, CatBoostRegressor, and RandomForestRegressor with identical untuned EXP-0010 configs and model-specific preprocessing.
- **Fixed Conditions:**
  - Target: ADR (original ADR units; MSE in ADR²; ADR == 0 rows retained; no target log transform).
  - Dataset: data/processed/H2_cleaned.csv (53,050 rows; unmodified).
  - Split: Locked 80/20 split (train=42440, test=10610 untouched, seed=42).
  - Validation: Exact EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, random_state=42) grouped strictly by the 19 V1 features (digest=939b68677866cd41; groups not redefined).
  - Shared models/shared/preprocessing/regression.py unmodified; no hyperparameter tuning, no pipeline integration, no ensembling.

### Protocol & Preprocessing
- **Preprocessing:** `{"base_version": "v1_plus_derived_totals_plus_calendar", "calendar_module": "src/hotel_booking/regression/experiments/exp_0009_calendar_features.py", "conditions": {"A_baseline_raw_week": {"calendar_numeric_features": ["ArrivalDateWeekNumber", "ArrivalDateDayOfMonth"], "label": "A: Baseline (Raw Week)"}, "B_cyclic_replace_week": {"calendar_numeric_features": ["ArrivalDateDayOfMonth", "ArrivalWeekSin", "ArrivalWeekCos"], "label": "B: Cyclic Only (No Raw Week)"}, "C_cyclic_plus_raw_week": {"calendar_numeric_features": ["ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "ArrivalWeekSin", "ArrivalWeekCos"], "label": "C: Raw Week + Cyclic"}}, "cyclic_formula": {"angle": "2 * pi * (ArrivalDateWeekNumber - 1) / 53", "cos_feature": "ArrivalWeekCos = cos(angle)", "period": 53, "sin_feature": "ArrivalWeekSin = sin(angle)", "week_53_handling": "Under SQL Server DATEPART(wk, date) every calendar year spans weeks 1..53 (740 training rows in week 53 across 2015-2016). Using P=53 maps every week 1..53 uniquely on the unit circle with week 53 one step before week 1, avoiding the week-53/week-1 collision produced by a naive P=52 formula."}, "cyclic_module": "src/hotel_booking/regression/experiments/exp_0011_cyclic_week_encoding.py", "derived_module": "src/hotel_booking/regression/experiments/exp_0005_derived_features.py", "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "n_input_features": 19, "training_week_stats": {"max_week": 53, "min_week": 1, "n_rows_week_1": 462, "n_rows_week_52": 413, "n_rows_week_53": 740, "n_unique_weeks": 53, "period": 53}, "v1_module": "models/shared/preprocessing/regression.py", "version": "v1_plus_derived_plus_calendar_cyclic_week_comparison"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"fold_verification": {"derived_features_excluded_from_group_key": true, "exact_single_validation_coverage_verified": true, "fold_assignment_digest": "939b68677866cd41", "folds": [{"fold": 1, "n_train_groups": 32008, "n_train_rows": 33944, "n_val_groups": 8003, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "a3a79ad478b6ef77"}, {"fold": 2, "n_train_groups": 32009, "n_train_rows": 33967, "n_val_groups": 8002, "n_val_rows": 8473, "overlapping_groups": 0, "val_indices_sha256_prefix": "571db7eca2151d06"}, {"fold": 3, "n_train_groups": 32009, "n_train_rows": 33974, "n_val_groups": 8002, "n_val_rows": 8466, "overlapping_groups": 0, "val_indices_sha256_prefix": "359e2c4839f6b14d"}, {"fold": 4, "n_train_groups": 32009, "n_train_rows": 33944, "n_val_groups": 8002, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "7d265e7e35e7fce8"}, {"fold": 5, "n_train_groups": 32009, "n_train_rows": 33931, "n_val_groups": 8002, "n_val_rows": 8509, "overlapping_groups": 0, "val_indices_sha256_prefix": "e43fbab6d58f5133"}], "group_key": "exact_19_approved_v1_features_canonical_tuple", "identical_folds_shared_across_all_configs": true, "n_duplicate_feature_groups": 1897, "n_rows_in_duplicate_groups": 4326, "n_splits": 5, "n_train_rows": 42440, "n_unique_groups": 40011, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "target_excluded_from_group_key": true, "zero_group_overlap_verified": true}, "hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=09867d9`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.14.10`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| XGBRegressor (A: Baseline (Raw Week)) | 16.7814 ± 0.5827 | 10.3962 ± 0.2187 | 0.8406 ± 0.0102 | 1.96 | 11.66 |
| XGBRegressor (B: Cyclic Only (No Raw Week)) | 16.7885 ± 0.7527 | 10.3592 ± 0.1665 | 0.8404 ± 0.0129 | 2.01 | 11.94 |
| XGBRegressor (C: Raw Week + Cyclic) | 16.7618 ± 0.6667 | 10.3939 ± 0.1989 | 0.8410 ± 0.0111 | 1.69 | 10.08 |
| CatBoostRegressor (A: Baseline (Raw Week)) | 16.5346 ± 0.5988 | 10.2144 ± 0.2018 | 0.8452 ± 0.0105 | 102.52 | 514.43 |
| CatBoostRegressor (B: Cyclic Only (No Raw Week)) | 16.4818 ± 0.6302 | 10.1556 ± 0.1879 | 0.8462 ± 0.0110 | 87.31 | 438.08 |
| CatBoostRegressor (C: Raw Week + Cyclic) | 16.4835 ± 0.6396 | 10.1449 ± 0.2048 | 0.8461 ± 0.0113 | 104.23 | 523.23 |
| RandomForestRegressor (A: Baseline (Raw Week)) | 16.9329 ± 0.9050 | 9.1921 ± 0.1716 | 0.8376 ± 0.0157 | 153.45 | 770.33 |
| RandomForestRegressor (B: Cyclic Only (No Raw Week)) | 16.9088 ± 0.8502 | 9.1728 ± 0.1554 | 0.8381 ± 0.0142 | 147.58 | 740.91 |
| RandomForestRegressor (C: Raw Week + Cyclic) | 16.9060 ± 0.8515 | 9.1616 ± 0.1599 | 0.8381 ± 0.0143 | 255.10 | 1279.19 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0011/exp_0011_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0011/exp_0011_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0011/exp_0011_comparison.md`

---
## EXP-0012 — model_comparison (`completed`)

- **Provenance:** `Recorded automatically` (`recorded_automatically`)
- **Experiment Timestamp:** `2026-12-04T03:29:32`
- **Logged At:** `2026-12-04T03:29:32`
- **Status:** `completed`
- **Decision:** Completed; pending human review before retaining or discarding ExtraTrees
- **Canonical Snapshot:** `docs/regression_journal/experiments/EXP-0012.json`

### Hypothesis & Context
- **Hypothesis:** ExtraTreesRegressor with randomized split thresholds may train faster than RandomForestRegressor on the 24-feature sparse OHE representation while reducing variance or matching RF's strong MAE/RMSE trade-off under 5-fold GroupKFold CV.
- **Reasoning:** 5-fold GroupKFold ExtraTreesRegressor benchmark completed on V1+Derived+Calendar (fold digest 939b68677866cd41): ExtraTreesRegressor: RMSE=18.0307±0.8672, MSE=325.86, MAE=9.5058, R²=0.8159, total=920.37s; vs historical EXP-0010 RandomForestRegressor: ΔRMSE=+1.0978 (+6.48%), ΔMAE=+0.3138 (+3.41%); vs historical EXP-0010 CatBoostRegressor: ΔRMSE=+1.4962 (+9.05%), ΔMAE=-0.7086 (-6.94%); vs historical EXP-0010 XGBRegressor: ΔRMSE=+1.2494 (+7.45%), ΔMAE=-0.8904 (-8.56%). Marked 'completed' pending human review; held-out test set untouched.
- **Changes:**
  - Benchmarked untuned sklearn.ensemble.ExtraTreesRegressor(random_state=42, n_jobs=-1) using EXP-0009's exact sparse OHE preprocessing pipeline (24 logical features).
  - Compared results against historical EXP-0010 baselines (RandomForestRegressor, CatBoostRegressor, XGBRegressor) without re-fitting those models.
- **Fixed Conditions:**
  - Target: ADR (original ADR units; MSE in ADR²; ADR == 0 rows retained; no target log transform).
  - Dataset: data/processed/H2_cleaned.csv (53,050 rows; unmodified).
  - Split: Locked 80/20 split (train=42440, test=10610 untouched, seed=42).
  - Validation: Exact EXP-0006 5-fold GroupKFold(n_splits=5, shuffle=True, random_state=42) grouped strictly by the 19 V1 features (digest=939b68677866cd41; groups not redefined).
  - Shared models/shared/preprocessing/regression.py unmodified; no hyperparameter tuning, no pipeline integration, no ensembling.

### Protocol & Preprocessing
- **Preprocessing:** `{"benchmark_module": "src/hotel_booking/regression/experiments/exp_0012_extra_trees_benchmark.py", "calendar_module": "src/hotel_booking/regression/experiments/exp_0009_calendar_features.py", "categorical_features": ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType", "ArrivalDayOfWeek"], "defaults": {"min_frequency": 10, "scale_numeric": false}, "derived_module": "src/hotel_booking/regression/experiments/exp_0005_derived_features.py", "features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "CustomerType"], "logical_feature_count": 24, "n_input_features": 19, "numeric_features": ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "TotalNights", "TotalGuests"], "v1_module": "models/shared/preprocessing/regression.py", "version": "v1_plus_derived_totals_plus_calendar"}`
- **Split Metadata:** `{"created_at": "2026-12-01T20:46:30", "n_rows": 53050, "n_test": 10610, "n_train": 42440, "random_state": 42, "stratify": "ADR == 0", "test_size": 0.2}`
- **CV Protocol:** `{"fold_verification": {"derived_features_excluded_from_group_key": true, "exact_single_validation_coverage_verified": true, "fold_assignment_digest": "939b68677866cd41", "folds": [{"fold": 1, "n_train_groups": 32008, "n_train_rows": 33944, "n_val_groups": 8003, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "a3a79ad478b6ef77"}, {"fold": 2, "n_train_groups": 32009, "n_train_rows": 33967, "n_val_groups": 8002, "n_val_rows": 8473, "overlapping_groups": 0, "val_indices_sha256_prefix": "571db7eca2151d06"}, {"fold": 3, "n_train_groups": 32009, "n_train_rows": 33974, "n_val_groups": 8002, "n_val_rows": 8466, "overlapping_groups": 0, "val_indices_sha256_prefix": "359e2c4839f6b14d"}, {"fold": 4, "n_train_groups": 32009, "n_train_rows": 33944, "n_val_groups": 8002, "n_val_rows": 8496, "overlapping_groups": 0, "val_indices_sha256_prefix": "7d265e7e35e7fce8"}, {"fold": 5, "n_train_groups": 32009, "n_train_rows": 33931, "n_val_groups": 8002, "n_val_rows": 8509, "overlapping_groups": 0, "val_indices_sha256_prefix": "e43fbab6d58f5133"}], "group_key": "exact_19_approved_v1_features_canonical_tuple", "identical_folds_shared_across_all_configs": true, "n_duplicate_feature_groups": 1897, "n_rows_in_duplicate_groups": 4326, "n_splits": 5, "n_train_rows": 42440, "n_unique_groups": 40011, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "target_excluded_from_group_key": true, "zero_group_overlap_verified": true}, "hyperparameter_tuning": false, "n_splits": 5, "preprocessing_fitted_inside_fold": true, "random_state": 42, "shuffle": true, "splitter": "GroupKFold", "test_set_evaluated": false}`
- **Reproducibility:** `git_commit=09867d9`, `git_branch=regression-experiment`, `git_dirty=True`, `dataset_sha256=79db0e364da4f17e66ca9b3a1ecfab50dc0d687a93ddbe48225e471365b6723d`, `split_sha256=14e1ada76dab86252661bcec6dc7d051470fcc2f4a4c7f233ca6f9671541210e`, `python=3.14.10`

### Cross-Validation Results

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV R² (mean ± std) | Mean Fold Fit (s) | Total CV (s) |
|---|---:|---:|---:|---:|---:|
| ExtraTreesRegressor (V1 + Derived + Calendar) | 18.0307 ± 0.8672 | 9.5058 ± 0.1725 | 0.8159 ± 0.0156 | 183.68 | 920.37 |

### Artifacts
- **split_json:** `outputs/results/regression/train_test_split_v1.json`
- **results_csv:** `outputs/results/regression/exp_0012/exp_0012_cv_results.csv`
- **results_json:** `outputs/results/regression/exp_0012/exp_0012_cv_results.json`
- **comparison_md:** `outputs/results/regression/exp_0012/exp_0012_comparison.md`

---
