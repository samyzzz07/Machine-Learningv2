# Audit of the Current Classification Pipeline

## 1. Executive Summary

This audit examines the existing Hotel Booking Cancellation Prediction (`IsCanceled`) pipeline in `src/hotel_booking/data/data_cleaning.py` and `src/hotel_booking/classification/`. All findings were verified directly against source code and the underlying CSV files (`data/raw/H2.csv`, `data/processed/H2_cleaned.csv`, `data/processed/H2_classification.csv`).

The existing pipeline is well-intentioned regarding leakage prevention—specifically using `StratifiedGroupKFold` on identical feature vectors and `ColumnTransformer` inside a `Pipeline`. However, it suffers from **six major weaknesses** that substantially depress performance and limit comparability:

1. **Over-aggressive feature removal (`LEAKAGE_COLUMNS` + `Company` + `RF_FEATURES`):** Dropping 9 columns in `preprocessing.py` (including legitimate or partially available booking-time signals like `ADR`, `DepositType`, and `TotalOfSpecialRequests`), dropping `Company` in `data_cleaning.py`, and dropping 9 more features in `RF_FEATURES` leaves the active Random Forest with only **13 features**.
2. **Loss of temporal seasonality:** `data_cleaning.py` drops `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, and `ArrivalDateDayOfMonth`, replacing them with a single `date` column, which `preprocessing.py` converts into a single monotonic integer `arrival_days = (date - 2015-01-01).dt.days`. Tree and linear models lose direct access to cyclical seasonality (month, week of year, day of week, holiday/peak seasons).
3. **Suboptimal encoding and scaling for tree models:** `feature_transformer.py` applies `OneHotEncoder(min_frequency=10, sparse_output=False)` to high-cardinality categoricals (`Country` with 166 levels, `Agent` with 224 levels) and `RobustScaler()` to numericals even for `RandomForestClassifier` and `HistGradientBoostingClassifier`. One-hot expansion dilutes `max_features="sqrt"` in Random Forest and prevents `HistGradientBoostingClassifier` from using native categorical splits.
4. **No final test-set evaluation in `main_pipeline.py`:** `main_pipeline.py` creates `(X_train, X_test)` via `split_data(df)`, runs 3-fold CV on `X_train`, and never evaluates on `X_test`, never saves metrics/artifacts, and never computes PR-AUC, confusion matrix, or inference time.
5. **Unexamined duplicate removal & target shift:** `data_cleaning.py` drops 25,902 exact duplicate rows (reducing 79,330 → 53,050 rows and shifting `IsCanceled` rate from **41.73%** down to **30.07%**). Notably, `Non Refund` deposits shrink from 12,868 rows (99.81% canceled) to 844 rows (97.16% canceled). While deduplication prevents trivial duplicate-row leakage, it materially alters the problem distribution compared to external benchmarks.
6. **Weak model diversity and untuned defaults:** `main_pipeline.py` only runs a single untuned `RandomForestClassifier(n_estimators=100, max_depth=None)` on 13 features.

---

## 2. End-to-End Execution Flow (Verified Against Source Code)

| Stage | File & Function | Input → Output | Verified Operations |
| :--- | :--- | :--- | :--- |
| 1. Raw Load | `src/hotel_booking/data/data_cleaning.py::load_h2` | `data/raw/H2.csv` `(79,330 × 31)` → DataFrame | Strips whitespace; converts `"NULL"` (all text cols) and `"NA"` (`Children`) to `pd.NA`; parses numerics and `ReservationStatusDate`. |
| 2. Shared Cleaning | `src/hotel_booking/data/data_cleaning.py::clean_data` | `(79,330 × 31)` → `data/processed/H2_cleaned.csv` `(53,050 × 27)` | Fills `Children=0` (4), `Agent=0` (8,131), `Country='Unknown'` (24); maps `Country=='CN'` → `'CHN'`; creates `date` (`YYYY-MM-DD`); drops `Company`, `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateDayOfMonth`, `ArrivalDateWeekNumber`; removes outlier/invalid rows (`ADR==5400`, `Babies in [9,10]`, `Adults==0`); drops exact duplicate rows (`keep="first"`). |
| 3. Classification Prep | `src/hotel_booking/classification/preprocessing.py::MakeClassificationCSV` | `H2_cleaned.csv` `(53,050 × 27)` → `H2_classification.csv` `(53,050 × 23)` | Drops 9 `LEAKAGE_COLUMNS`; redundantly re-applies `fillna` for `Children`/`Country`/`Agent` (already 0 missing); engineers 5 features (`has_agent`, `total_guests`, `total_nights`, `has_children`, `is_prev_canceller`); converts `date` → `arrival_days` (days since `2015-01-01`) and drops `date`. |
| 4. Train/Test Split | `src/hotel_booking/classification/data_split.py::split_data` | `H2_classification.csv` → 80/20 split | Groups identical feature rows via `X.groupby(list(X.columns)).ngroup()` (49,984 unique groups; 3,066 feature-duplicate rows; 402 groups / 1,101 rows with conflicting labels). Takes Fold 0 of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` as train/test. |
| 5. Feature Transform | `src/hotel_booking/classification/feature_transformer.py::build_preprocessor` | DataFrame → dense NumPy array | `ColumnTransformer`: `RobustScaler()` on 11 numericals; `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)` on 7 categoricals; `"passthrough"` on 4 binaries; `remainder="drop"`. |
| 6. Model & Pipeline | `src/hotel_booking/classification/models.py::build_rf` / `build_hgb` | `Pipeline([preprocessor, classifier])` | Filters `ColumnTransformer` columns down to `RF_FEATURES` (13) or `HGB_FEATURES` (13). Default RF: `n_estimators=100, max_depth=None, max_features="sqrt"`. Default HGB: `learning_rate=0.1, max_iter=100, max_leaf_nodes=31`. |
| 7. Evaluation | `src/hotel_booking/classification/experiments/utils/evaluate.py::evaluate_cv` | `X_train, y_train, groups_train` | 3-fold `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` reporting `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, and `fit_time`. **Does not evaluate `X_test`.** |

### Supporting Files Inspected
- `src/hotel_booking/classification/experiments/utils/feature_importance.py`: Computes out-of-fold `permutation_importance` (`scoring="roc_auc"`, `n_repeats=3`) across the 3 CV folds.
- `src/hotel_booking/classification/experiments/utils/feature_selection.py`: Defines 3 manual feature-drop experiments for HGB and 3 for RF based on permutation importance.
- `notebooks/archive/hotel_cancellation_hgb_extended_experiments_leakage_fixed.ipynb`: An exploratory notebook using `H2_cleaned.csv` with **24 predictors** (dropping only `ReservationStatus` and `ReservationStatusDate`, keeping `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces`, `ADR`, `DepositType`, `TotalOfSpecialRequests`), reporting ~0.900 CV ROC-AUC with tuned HGB. Note that this notebook is **not** connected to `main_pipeline.py` and includes post-booking leakage features (`RequiredCarParkingSpaces`, `AssignedRoomType`, `BookingChanges`).

---

## 3. Detailed Technical Findings

### 3.1 Dataset & Target Distribution
- **Raw (`data/raw/H2.csv`)**: 79,330 rows × 31 columns. Target `IsCanceled`: 46,228 (58.27%) not canceled, 33,102 (41.73%) canceled.
- **Cleaned (`data/processed/H2_cleaned.csv`)**: 53,050 rows × 27 columns. Target `IsCanceled`: 37,097 (69.93%) not canceled, 15,953 (30.07%) canceled. Moderate class imbalance (~2.33:1 negative-to-positive ratio).
- **Date range**: `2015-07-01` to `2017-08-31` (26 months).

### 3.2 Why the Benchmark Branch (95.58% RF / 95.92% Ensemble ROC-AUC) Is Not Directly Comparable
The previous branch reported:
- Random Forest: **95.58% test ROC-AUC**
- XGBoost: **94.99% test ROC-AUC**
- Extra Trees: **94.96% test ROC-AUC**
- Weighted Blending: **95.92% test ROC-AUC**
- Logistic Regression: **90.41% test ROC-AUC**

Comparing our current pipeline against these numbers directly would be invalid for **four concrete reasons**:
1. **Duplicate-row leakage / dataset differences:** On raw `H2.csv` (79,330 rows), 25,902 rows are exact duplicates (mostly group/Non-Refund bookings). A standard `StratifiedKFold` / random `train_test_split` places identical rows in both train and test—inflating tree-based models (especially unpruned RF/ExtraTrees) by ~5–10 ROC-AUC points.
2. **Feature set differences (post-booking leakage):** Including `RequiredCarParkingSpaces` (0.00% cancel rate across 1,888 rows), `AssignedRoomType != ReservedRoomType` (5.26% vs 33.20% cancel rate), `BookingChanges`, and `DaysInWaitingList` gives models strong post-booking signals unavailable at booking creation.
3. **Excluded legitimate booking-time features:** Our current pipeline also dropped `ADR`, `DepositType`, `TotalOfSpecialRequests`, `Company`, and all cyclical date components—signals that *are* available (or mostly available) at booking creation and substantially boost ROC-AUC.
4. **Metric mismatch warning:** Always compare ROC-AUC to ROC-AUC (and PR-AUC, F1, Accuracy) on the **exact same dataset, feature availability tier, and split strategy**.

### 3.3 Random vs. Chronological Splitting
Hotel bookings are time-dependent (`2015-07-01` to `2017-08-31`):
- **Random / StratifiedGroupKFold split** evaluates interpolation across the same calendar years (2015–2017). It prevents identical-booking leakage across folds, which is good, **but** allows `arrival_days` to leak temporal neighborhood trends (e.g., an event week in July 2016 appears in both train and test).
- **Chronological holdout** (e.g., train on bookings arriving before `2017-04-01`, test on `2017-04-01` to `2017-08-31`) tests true **future generalization**—how well the model predicts cancellations for upcoming seasons it has never seen.
- **Recommendation:** Keep the existing `StratifiedGroupKFold` split as the primary apples-to-apples benchmark against the current pipeline, AND run a dedicated **chronological holdout evaluation** in our generalization analysis to measure temporal drift (and observe whether raw `arrival_days` hurts future generalization!).

### 3.4 Preprocessing & Modeling Weaknesses
- **Redundant imputation:** `preprocessing.py` runs `fillna` on `Children`, `Country`, `Agent` even though `H2_cleaned.csv` already has 0 missing values—and more importantly, imputation happens *before* splitting (low risk for constant fills like `0`/`"Unknown"`, but breaks pipeline encapsulation).
- **No outlier strategy beyond 3 hardcoded row drops:** `ADR == 0` (947 rows in cleaned data), extreme `LeadTime` (>400 days), and extreme `PreviousCancellations` are left unexamined.
- **High-cardinality encoding mismatch:** `Agent` (integer ID, 224 unique values) and `Country` (166 unique values) are one-hot encoded with `min_frequency=10`, producing ~100+ binary columns. Target Encoding (fitted strictly inside CV folds), Frequency Encoding, and native categorical handling (LightGBM/CatBoost/HGB) are far better suited.
- **Missing baseline diagnostics:** `main_pipeline.py` uses `n_splits=3` CV only, never computes PR-AUC, never optimizes classification threshold on OOF predictions, and never evaluates on the held-out test set.

### 3.5 Missing Dependencies Identified
Checking the active Python 3.13.7 environment revealed:
- **Installed:** `numpy`, `pandas`, `scikit-learn` (1.8.0), `scipy`, `xgboost` (3.2.0), `lightgbm` (4.6.0), `catboost` (1.2.10), `matplotlib`, `plotly`, `joblib`.
- **Missing:** `optuna` (required for Phase 5 Optuna hyperparameter optimization). Per instructions, `optuna` has **not** been installed automatically; Phase 5 will report this and provide ready-to-run Optuna code plus a `RandomizedSearchCV` fallback unless permission to install `optuna` is granted.
