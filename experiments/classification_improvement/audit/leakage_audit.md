# Data Leakage & Contamination Audit

## 1. Classification of Leakage Types in This Project

| Leakage Type | Risk Level | Where Found | Status in Current Pipeline | Status in Experimental Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **Direct Target Leakage** | Critical | `ReservationStatus`, `ReservationStatusDate` | Prevented (dropped in `preprocessing.py`) | **Strictly excluded** |
| **Post-Booking Operational Leakage** | High | `RequiredCarParkingSpaces` (0.00% cancel on 1,888 rows!), `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList` | Prevented in `main_pipeline.py`, **present in `notebooks/archive/hotel_cancellation_hgb_extended_experiments_leakage_fixed.ipynb`** | **Strictly excluded** from all booking-creation models |
| **Ambiguous-Timing Leakage** | Medium | `TotalOfSpecialRequests`, `ADR` (minor post-booking edits), `DepositType` (PMS artifact) | All dropped blindly in `preprocessing.py` | **Explicitly separated into Tier A (Strict) vs. Tier B (+ Special Requests)** with ablation reporting |
| **Duplicate-Row Train/Test Contamination** | High | Raw `H2.csv` has 25,902 exact duplicate rows (32.7% of data) | Mitigated via `drop_duplicates` + `StratifiedGroupKFold` | **Preserved**: we keep `StratifiedGroupKFold` on identical feature vectors AND test chronological holdout |
| **Preprocessing / Encoding Leakage** | Medium | `data_cleaning.py` & `preprocessing.py` impute before splitting (constant fills only, so zero statistical leakage, though not pipeline-encapsulated) | Mostly prevented via `Pipeline` + `ColumnTransformer` | **100% inside `Pipeline`**, fitted strictly on training folds (including target encoders, scalers, feature selectors, PCA/LDA) |
| **Temporal Neighborhood Leakage** | Medium | `arrival_days` under random/grouped CV allows predicting a day using bookings from the exact same week | **Unaddressed** in current pipeline | **Tested explicitly** via chronological holdout (`train < 2017-04-01`, `test >= 2017-04-01`) and `arrival_days` ablation |
| **Test-Set Overfitting / Selection Leakage** | Medium | Selecting features, tuning hyperparameters, or tuning thresholds on `X_test` | Current `main_pipeline.py` never touches `X_test` | **Enforced**: all CV, Optuna/tuning, OOF stacking/blending, and threshold selection use `X_train` only; `X_test` is evaluated once at the end |

---

## 2. Deep Dive: Surprising Leakage Findings

### 2.1 `RequiredCarParkingSpaces` Is Almost Certainly Post-Booking Leakage
In `H2_cleaned.csv`:
- `RequiredCarParkingSpaces == 0`: **51,162 bookings**, **31.18% canceled** (15,953 cancellations).
- `RequiredCarParkingSpaces >= 1`: **1,888 bookings**, **0.00% canceled** (**0 cancellations**).

A 0.00% cancellation rate across nearly 1,900 reservations is statistically impossible if parking requests were recorded independently at booking creation (even non-cancel-prone segments like `Babies == 1` still cancel 17.6% of the time). In the H2 hotel PMS, parking spaces are either assigned at check-in or zeroed out upon cancellation. **Any model or benchmark that includes `RequiredCarParkingSpaces` is leaking the check-in outcome.**

### 2.2 `AssignedRoomType` vs. `ReservedRoomType`
When `AssignedRoomType == ReservedRoomType` (47,103 rows), the cancellation rate is **33.20%**. When `AssignedRoomType != ReservedRoomType` (5,947 rows), the cancellation rate drops to **5.26%**. Hotels assign a different room (upgrade or operational reallocation) primarily when the guest is about to arrive or checks in—meaning canceled bookings rarely have a changed `AssignedRoomType`.

### 2.3 Conflicting Labels on Identical Feature Vectors
In `H2_classification.csv` (after dropping the 9 columns):
- Out of 53,050 rows, there are **49,984 unique feature combinations** (3,066 feature-duplicate rows).
- **402 unique feature groups (1,101 rows)** have **both `IsCanceled=0` and `IsCanceled=1`**!
- This represents an irreducible Bayes error floor under the reduced feature set: two bookings with the exact same 22 features had opposite outcomes. Restoring legitimate booking-creation features (`ADR`, `DepositType`, `has_company`, arrival seasonality) helps disambiguate many of these identical-feature groups!

### 2.4 Why External Benchmarks Hit ~95% ROC-AUC
External benchmarks on the Hotel Booking Demand dataset that report ~95% ROC-AUC typically combine:
1. All 79,330 rows (keeping 25,902 exact duplicates) with random `StratifiedKFold`, allowing identical group-booking rows in both train and test.
2. Post-booking features (`RequiredCarParkingSpaces`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`).
3. Booking-time features dropped by our current pipeline (`ADR`, `DepositType`, `TotalOfSpecialRequests`, `Company`).

Our experimental pipeline will **never** use duplicate leakage or post-booking leakage—our goal is to maximize genuine, deployable booking-creation ROC-AUC and PR-AUC.
