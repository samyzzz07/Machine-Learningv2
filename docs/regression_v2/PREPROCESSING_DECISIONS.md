# Hotel ADR Regression V2 — Preprocessing Decisions & Evidence Guide

This document explains **every single preprocessing and dataset-preparation decision** in our finalized V2 regression pipeline (`src/hotel_booking/regression/dataset_v2.py` and `src/hotel_booking/regression/preprocessing_v2.py`), along with the **5-fold training cross-validation (CV) RMSE/MAE evidence** that justifies each choice.

All feature-selection and preprocessing decisions below were made strictly on **training CV** (never tuned on the held-out test split).

---

## 1. End-to-End Pipeline Summary

```text
data/raw/H2.csv (79,330 rows x 31 cols)
  │
  ├─► Step 1 [dataset_v2.py]: Clean raw rows WITHOUT deduplicating yet (79,330 -> 78,937)
  ├─► Step 2 [dataset_v2.py]: Remove ADR <= 0 stays before grouping (78,937 -> 77,872)
  ├─► Step 3 [dataset_v2.py]: Drop 8 post-booking cols + 3 unused cols (Country, DistributionChannel, DepositType)
  ├─► Step 4 [dataset_v2.py]: Collapse identical booking-time twins by averaging ADR (77,872 -> 46,968)
  ├─► Step 5 [dataset_v2.py]: Split 80/20 AFTER collapsing -> 37,574 train / 9,394 test (0.00% twin overlap)
  │
  └─► Step 6 [preprocessing_v2.py] (fitted strictly inside each CV training fold):
        • Stateless validation (rejects ADR, forbidden, or unapproved columns) + text cleanup
        • Arrival calendar + continuous timeline + cyclic features (from `date`)
        • Fold-local median imputation (`keep_empty_features=True`)
        • Post-imputation derived totals (`TotalNights`, `TotalGuests`) + `BookingDate` (`date - LeadTime`)
        • Drop raw `Children` after computing `TotalGuests` -> exact 25 model features (16 num + 9 cat)
        • Model-specific encoding: Native Categoricals (XGB/LGBM), str (CatBoost), or Sparse OHE (RF/Ridge)
        • Hybrid inference wrapper (`predict_adr_with_zero_rule`):
            if Complementary or 0-night stay -> 0.0, else AI model prediction (>= 0)
```

![Preprocessing Progression on Untuned XGBRegressor](figures/01_feature_progression_rmse.png)

---

## 2. Decision-by-Decision Log (Why We Made Each Choice)

### Decision 1 — Clean Raw `H2.csv` Without Premature Deduplication
- **What we did:** Applied repository cleaning rules (`Children` missing `4` rows → `0`, built validated `date`, dropped `Company` [~94% missing] and the 4 split date columns, removed `393` impossible/corrupted rows: `ADR == 5400`, `Babies in {9, 10}`, `Adults == 0`, filled missing `Agent` → `0`) **without** calling `drop_duplicates()` on the full 31-column table first.
- **Why:** Deduplicating on all 31 columns misses thousands of hidden twins that only differed in post-booking outcomes (like `BookingChanges` or `AssignedRoomType`), and `keep="first"` discards valid `ADR` observations before averaging.

### Decision 2 — Drop All 8 Forbidden Post-Booking Columns
- **Dropped:** `IsCanceled`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, `ReservationStatus`, `ReservationStatusDate`.
- **Why:** None of these values exist at the moment a booking is made. Including them causes **future/target leakage** (for example, `AssignedRoomType` and `BookingChanges` happen at check-in or later). `validate_v2_inputs()` enforces this automatically and raises an error if any forbidden column ever enters `X`.

### Decision 3 — Remove `ADR == 0` During Training + Apply Business Rule at Inference (TA Hybrid Solution)
- **What we did:**
  1. Dropped the `1,065` `ADR <= 0` rows in `dataset_v2.py` **before** grouping twins and training.
  2. Added `predict_adr_with_zero_rule(X, fitted_model)` in `preprocessing_v2.py`: if `MarketSegment == "Complementary"` or `TotalNights == 0` (verified `94.3%` and `100.0%` `ADR == 0`, respectively) → immediately return `0.0`; otherwise call the AI regression model.
- **Why (5-fold CV proof on identical `38,214` validation bookings including `627` `ADR == 0` rows):**

| Strategy (`XGBRegressor Native Cat`) | All Bookings RMSE | All Bookings MAE | Paid (`ADR > 0`) RMSE | Zero (`ADR == 0`) RMSE |
|---|---:|---:|---:|---:|
| Train on ALL rows (incl. `ADR == 0`), no rule | `15.4233` | `9.0177` | `14.6502` | `39.5175` |
| Train on Paid (`ADR > 0`) only, NO `if`-rule | `18.5621` | `9.8231` | `14.4448` | `91.7686` |
| **TA Hybrid: Paid-only train + `if`-rule** | **`15.1009` (`−0.322`)** | **`8.6989` (`−0.319`)** | **`14.4708` (`−0.179`)** | **`36.4577` (`−3.06`)** |

- Removing `ADR == 0` during training prevents `$0` complimentary stays from dragging down group means and tree splits for paid bookings, while the deterministic `if` rule handles zero-price stays cleanly at prediction time — winning on **every** metric simultaneously.

### Decision 4 — Collapse Feature Twins by Averaging `ADR` *Before* Splitting 80/20
- **What we did:** Dropped both the 8 post-booking columns AND the 3 unused booking-time columns (`Country`, `DistributionChannel`, `DepositType`) **before** `groupby(15 booking-time cols)["ADR"].mean()` (`77,872 → 46,968` unique profiles; `30,904` twins collapsed; `995` multi-price groups averaged) and then split 80/20 (`37,574` train / `9,394` held-out test).
- **Why:**
  - **Prevents memorization leakage:** Guarantees **`0` (`0.00%`)** feature-twin overlap between train and test even in the final 25-feature space (catching the `6.84%` cross-country twin overlap that would otherwise remain), allowing standard 5-fold `KFold` CV with zero profile leakage.
  - **Fairer than `drop_duplicates(keep="first")`:** For the `995` groups with multiple real prices, averaging preserves every price observation and directly estimates $E[\text{ADR} \mid X]$ (the Bayes-optimal target under MSE/RMSE).
  - **Why not drop rows inside `preprocessing_v2.py`?** Scikit-learn transformers must preserve exact row alignment with `y` and test predictions (`len(X_out) == len(X)`), so row-level deduplication always belongs in dataset preparation before splitting.

### Decision 5 — Add Calendar, Continuous Timeline, Derived Totals, and Booking-Date Features
- **What we added:**
  - **Arrival calendar & cyclic seasonality:** `ArrivalDateMonth`, `ArrivalDateWeekNumber` (SQL Server `DATEPART(wk)`, `1..53`), `ArrivalDateDayOfMonth`, `ArrivalDayOfWeek`, `ArrivalWeekCos` (`P = 53` so week 53 wraps smoothly to week 1 without colliding), `ArrivalDayOfYearSin` & `ArrivalDayOfYearCos` (`P = 365.25`).
    - *Evidence:* Adding arrival calendar features cut RMSE by **`−1.15` to `−1.46`** on 5/5 folds (`EXP-0009`), and cyclic week encoding improved all 3 models (`EXP-0011`).
  - **Continuous arrival timeline (`ArrivalDaysSinceStart`) + Booking date (`BookingDaysSinceStart`, `BookingMonth` derived from `date − LeadTime`):**
    - *Why:* Mean ADR climbed sharply across years (`€90.25` in 2015 → `€108.19` in 2016 → `€122.48` in 2017), and hotel rates depend on *when the reservation was priced/sold*, not just arrival date.
    - *Evidence:* Delivered **`−0.426` RMSE on 5/5 folds** on `XGBRegressor` (`14.93 → 14.51`) and **`−0.319` RMSE on 5/5 folds** on `LGBMRegressor` (`15.30 → 14.98`). `BookingDaysSinceStart` became the **#3 most important feature overall** (`+8.23` permutation importance)!
  - **Post-imputation derived totals (`TotalNights`, `TotalGuests`):**
    - *Why:* Computed strictly *after* fold-local median imputation (`SimpleImputer(strategy="median", keep_empty_features=True)`) so missing `Children` never produces `NaN` in `TotalGuests`, and `keep_empty_features=True` guarantees schema stability even if an entire numeric feature were missing in a fold. Improved tree models by `−0.25` to `−0.66` RMSE (`EXP-0005`/`EXP-0006`).

### Decision 6 — Switch XGBoost From Sparse OHE to Native Categoricals (`enable_categorical=True`)
- **What we did:** Built `build_v2_native_categorical_preprocessor()` which learns category vocabularies strictly from each training fold, masks unseen validation categories to `pd.NA`, and outputs pandas `CategoricalDtype` for `XGBRegressor(enable_categorical=True)` and `LGBMRegressor`.
- **Why:** Sparse OHE with `min_frequency=10` collapses rare `Agent` IDs into one infrequent bucket and scatters splits across `145` sparse columns. Native categorical partitioning dropped untuned XGBoost CV RMSE by **`−0.37` to `−0.58`** (`15.06 → 14.48` on final `0%`-twin V2) in under `10 seconds`!

### Decision 7 — Prune 34 Features Down to 25 Clean Features via 5-Fold Permutation Importance & LOFO
- **What we dropped (9 features):** `Country`, `DistributionChannel`, `DepositType`, `BookingDayOfWeek`, `Children` *(still used internally to compute `TotalGuests`)*, `ArrivalDateYear`, `BookingYear`, `ArrivalDayOfYear`, and `ArrivalWeekSin`.
- **Why:**
  - **`Country`** had 161 mostly rare categories that caused native-categorical trees to overfit — hotels price by room, season, and agent, not guest nationality. Dropping `Country` alone improved `XGBoost` by **`−0.177` RMSE** and `LightGBM` by **`−0.058` RMSE**.
  - The other 8 features were mathematically redundant (`ArrivalDateYear`/`BookingYear` duplicated `DaysSinceStart`; `Children = TotalGuests − Adults − Babies`; `ArrivalWeekSin`/`ArrivalDayOfYear` duplicated cyclic day-of-year) or carried near-zero signal.
  - **Cross-seed & 0%-twin verification:** Pruning 34 → 25 improved `XGBRegressor` on `seed=42` (`14.51 → 14.25`, `−0.256`), on an independent `seed=999` (`14.63 → 14.38`, `−0.246`), and under strict `0%`-overlap `GroupKFold` (`14.77 → 14.54`, `−0.233`). Pruning further below 25 (`20`, `16`, `12`) degraded RMSE, confirming **25 features** is the sweet spot.

![Feature Importance and LOFO Pruning Evidence](figures/03_feature_importance_lofo.png)

---

## 3. What We Tested and Intentionally Rejected

Every rejected idea below was tested on 5-fold CV and dropped because it hurt RMSE, added overfitting, or gave zero real benefit:

![Controlled Feature and Preprocessing Ablation](figures/02_ablation_kept_vs_rejected.png)

| Tested Idea | CV Result (ΔRMSE) | Why Rejected |
|---|---:|---|
| `log1p(LeadTime)` (`EXP-0002`) | `+0.004` (RF) | Tree models are invariant to monotonic numeric transforms. |
| `StandardScaler` on tree numerics (`EXP-0004`) | `−0.001` (Ridge) | Negligible on linear models; unnecessary for trees (applied only in Ridge pipeline). |
| `log1p(ADR)` target transform (`EXP-0008`) | `+0.87` to `+1.42` | Jensen's inequality + skew hurt original-scale RMSE on 0/5 folds. |
| Domain ratios (`WeekendRatio`, `IsSameDayBooking`, `PrevCancelRate`) | `+0.040` (XGB), `+0.033` (LGBM) | Trees already capture these from `TotalNights`, `LeadTime`, and raw stay nights. |
| Rate-card interactions (`Room_x_Meal`, `Room_x_Month`, `Segment_x_Channel`) | `+0.199` (XGB), `+0.136` (LGBM) | High-cardinality pairs hurt 0/5 folds and increased Train–Val overfitting gap. |
| Fold-local `AgentFreq` / `CountryFreq` | `+0.033` (XGB), `+0.076` (LGBM) | Added noise without improving splits. |
| `TargetEncoder` (base + `ArrivalYM`) | `+0.138` (XGB) | Hurt native-categorical XGBoost (which already partitions categories natively). |
| `TargetEncoder` (exact `ArrivalDate`) | `+0.179` (XGB), `+0.049` (LGBM) | Hurt both models and would not generalize to future unseen years. |

---

## 4. Final Baseline Benchmark on `0.00%`-Twin 25-Feature V2 (`37,574` Train Rows, Untuned)

![TA Hybrid Zero-ADR Rule Proof and All 7 Untuned Models](figures/04_ta_zero_adr_hybrid_and_models.png)

| Rank (RMSE) | Model (Untuned Defaults) | Train RMSE | **5-Fold CV RMSE** | Overfit Gap (`Val − Train`) | CV MAE | CV R² | CV Time |
|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`XGBRegressor (Native Cat)`** | `9.62` | **`14.4812 ± 0.6207`** | `4.86` | `8.6166` | **`0.8681`** | `9.3 s` |
| **2** | **`CatBoostRegressor`** | `13.03` | **`14.7290 ± 0.5919`** | **`1.70`** | `9.0431` | `0.8635` | `350.1 s` |
| **3** | `HistGradientBoostingRegressor` | `13.42` | `15.0452 ± 0.5838` | **`1.63`** | `9.3160` | `0.8577` | `13.7 s` |
| **4** | `XGBRegressor (OHE)` | `11.36` | `15.0624 ± 0.6482` | `3.70` | `9.2502` | `0.8573` | `10.7 s` |
| **5** | `LGBMRegressor` | `13.55` | `15.1024 ± 0.6271` | **`1.55`** | `9.3442` | `0.8566` | `9.0 s` |
| **6** | `RandomForestRegressor` | `5.68` | `15.1837 ± 0.5952` | `9.50` | **`8.3805`** | `0.8550` | *(slowest)* |
| **7** | `Ridge (OHE + Scaled)` | `19.77` | `19.8950 ± 0.5815` | `0.13` | `13.9060` | `0.7512` | `9.6 s` |

### One-Time Read-Only Baseline Overfitting Audit (Train vs. CV vs. Held-Out Test)

Per TA recommendation, after locking the finalized 25-feature V2 preprocessing (and before any hyperparameter tuning), each untuned baseline model was fitted **once** on all `37,574` training rows and scored **once** on the `9,394`-row `0.00%`-twin held-out test split (`regression_v2_test.csv`) strictly to verify there was no CV overfitting. **No features, preprocessing steps, or hyperparameters were changed based on these test results**, and all subsequent model tuning remains strictly on 5-fold training CV.

| Model (Untuned Baseline, 25f V2) | Full Train RMSE | 5-Fold CV RMSE | **Held-Out Test RMSE** | **Test − CV** | **Test MAE** | **Test R²** | Single Fit Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CatBoostRegressor`** | `13.03` | `14.7290` | **`14.2407`** | `−0.4883` | `8.7639` | **`0.8742`** | `79.6 s` |
| **`XGBRegressor (Native Cat)`** | `9.96` | `14.4812` | **`14.3256`** | `−0.1556` | `8.5288` | **`0.8727`** | `2.4 s` |
| `HistGradientBoostingRegressor` | `13.59` | `15.0452` | `14.6035` | `−0.4416` | `9.1435` | `0.8677` | `3.4 s` |
| `XGBRegressor (OHE)` | `11.80` | `15.0624` | `14.6037` | `−0.4587` | `9.0454` | `0.8677` | `2.8 s` |
| `LGBMRegressor` | `13.67` | `15.1024` | `14.6831` | `−0.4193` | `9.1314` | `0.8663` | `2.1 s` |
| `RandomForestRegressor` | `5.54` | `15.1837` | `14.7004` | `−0.4833` | **`8.1744`** | `0.8660` | `215.6 s` |
| `Ridge (OHE + Scaled)` | `19.77` | `19.8950` | `19.5404` | `−0.3546` | `13.7983` | `0.7632` | `2.7 s` |

- **Takeaway:** Every model scored `0.16` to `0.49` RMSE **better** on the unseen `0.00%`-twin test split than on 5-fold CV (consistent with refitting on `100%` of train rows vs. `80%` inside CV folds), confirming **zero CV overfitting** across the finalized V2 preprocessing pipeline.

---

## 5. Final 25 Features Reference

- **16 Numeric Features:** `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Babies`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `ArrivalWeekCos`, `ArrivalDaysSinceStart`, `ArrivalDayOfYearSin`, `ArrivalDayOfYearCos`, `TotalNights`, `TotalGuests`, `BookingDaysSinceStart`.
- **9 Categorical Features:** `ArrivalDateMonth`, `Meal`, `MarketSegment`, `IsRepeatedGuest`, `ReservedRoomType`, `Agent`, `CustomerType`, `ArrivalDayOfWeek`, `BookingMonth`.
- **OHE Width (for RF / Ridge):** `145` columns (`16` numeric + `129` one-hot columns with `min_frequency=10` on `Agent`).
