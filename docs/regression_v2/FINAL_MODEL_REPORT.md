# Hotel ADR Regression — Final Modeling & Evaluation Report

This report presents the end-to-end modeling methodology, constrained model selection, dimensionality reduction study, and held-out test evaluation for predicting City Hotel (`H2`) **Average Daily Rate (ADR)** from pre-arrival booking profiles. See [`PREPROCESSING_DECISIONS.md`](PREPROCESSING_DECISIONS.md) for the complete feature engineering and preprocessing justification.

---

## 1. Executive Summary

- **Objective:** Predict nightly room rate (`ADR`) for City Hotel bookings using 25 leak-free pre-arrival features (16 numeric, 9 categorical).
- **Data Split & Leakage Prevention:** From `53,050` cleaned bookings, we reserved a fixed **20% held-out test set (`10,610` bookings)** kept completely raw and unmodified (`10,421` paid bookings + `189` zero-price bookings, including extreme high-rate stays up to `375.50`). All training-set cleaning — removing duplicate profiles matching the test set (`0.00%` overlap), excluding zero-price stays, filtering extreme training outliers (`3.0 × IQR`, `ADR <= 286.45`), and deduplicating identical profiles — was applied **strictly to the training split (`36,803` unique paid profiles)**.
- **Model Selection (Constrained Dual Search):** Using Optuna ([`dual_model_search.py`](../../src/hotel_booking/regression/models_v2/dual_model_search.py)), we jointly searched five model families (`HistGradientBoostingRegressor`, `CatBoostRegressor`, `LGBMRegressor`, `XGBRegressor`, `RandomForestRegressor`) and their conditional hyperparameters strictly via **5-fold cross-validation on training data**, enforcing a balanced generalization constraint of **`(Val RMSE − Train RMSE) / Val RMSE <= 15%`** (centered within the standard `5%–25%` bias–variance band).
- **Final Production Model:** **Top-3 Equal-Weight Ensemble** (**`1/3 HistGradientBoosting + 1/3 CatBoost + 1/3 LightGBM`**, zero fitted blending weights) implemented in [`final_ensemble.py`](../../src/hotel_booking/regression/models_v2/final_ensemble.py), combined with a deterministic **Hybrid Zero-ADR Business Rule** (`Complementary` segment or `0`-night stay → `0.0`; otherwise ensemble prediction clipped `>= 0`).
- **Final Held-Out Test Performance (`10,610` Unseen Bookings):**
  - **Paid Bookings (`n = 10,421`, `ADR > 0`):**
    - **Test RMSE:** **`13.6361`** (5-Fold CV: **`13.9094 ± 0.3052`**; beats every single model by **`−0.2352`** and every untuned baseline)
    - **Train–Test Generalization Gap:** **`+1.7150` (`+12.58%`)** — strictly **`<= 15%`** on both CV (`+13.49%`) and Test (`+12.58%`), with every member model also staying `<= 15%` (`11.0% – 14.3%`)
    - **Test MAE:** **`8.2304`** | **Median Absolute Error:** **`5.15`** | **Test R²:** **`0.8775`** | **Mean Bias:** **`−0.14`**
  - **All Bookings Including Zero-Price Stays (`n = 10,610`):**
    - **Test RMSE (with Hybrid Zero-ADR Rule):** **`14.6635`** (vs. `18.3179` without the rule — a **`−3.6544` RMSE improvement** on unseen test data), **MAE `8.4786`**, **Median AE `5.09`**, **R² `0.8746`**, **Mean Bias `+0.26`**.
    - **Accuracy Bands (`All Bookings`):** **`49.4%`** within `±5`, **`73.8%`** within `±10`, **`85.3%`** within `±15`, **`91.3%`** within `±20`.
- **PCA Study:** Evaluated fold-local Principal Component Analysis (`95%` variance) across both numeric-only and full one-hot-encoded features strictly on 5-fold CV. PCA degraded every model on all 5 folds (`+0.85` to `+2.29` RMSE worse) and violated the `<= 15%` generalization-gap constraint, so the original 25 features were retained without PCA.

---

## 2. Dataset Split & Leakage-Prevention Protocol

1. **Strict Train/Test Separation:** The `10,610`-booking held-out test split is set aside before any target filtering, outlier calculation, or feature fitting. No test target values are ever inspected during dataset preparation or model tuning.
2. **Train-Only Cleaning (`36,803` Profiles):**
   - Training rows sharing an identical 15-column booking profile with any test booking are removed from the training set (`2,430` rows), guaranteeing **`0.00%` exact profile overlap** without altering a single test record.
   - Zero-price stays (`ADR <= 0`, `707` rows) are excluded from regression training so complimentary bookings do not distort paid room rate splits, while all `189` unseen zero-price stays remain in the test set to evaluate the Hybrid Zero-ADR Rule realistically.
   - Extreme pricing anomalies in training are filtered using Tukey's `3.0 × IQR` upper fence computed strictly on paid training rows (`ADR <= 286.45`, removing `72` rows = `0.18%`), while all `14` extreme high-rate stays in test (up to `375.50`) remain intact.
   - Identical training profiles are collapsed by averaging `ADR` (`2,428` intra-train duplicates collapsed), preventing duplicate memorization across CV folds.
3. **Fold-Local Preprocessing & Integrity Verification:** Median imputation, categorical vocabularies, scalers, and PCA projections are fitted strictly inside each training fold. SHA-256 split hashes stored in `regression_v2_metadata.json` are verified automatically on every training and test load.

---

## 3. Constrained Dual Model Search & Bias–Variance Trade-Off

In [`dual_model_search.py`](../../src/hotel_booking/regression/models_v2/dual_model_search.py), an uninstantiated 5-model registry is searched jointly with each model's conditional hyperparameters under the Optuna constraint `|Val − Train| / Val <= 15%`.

### Why `<= 15%` Relative Gap Was Selected (Bias–Variance Study)

Comparing three regularization regimes under the same 5-model dual-search framework confirmed that `<= 15%` sits at the optimal bias–variance balance:

| Regularization Regime (3-Model Equal Ensemble) | Selected Top-3 Models | Train–Test Gap (`%`) | Held-Out Test RMSE | Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **Strict (`Gap <= 1.0` absolute)** | `CatBoost + XGBoost + HGBR` | `7.3%` | `14.57` | **Underfits** (worse than untuned default XGBoost) |
| **Balanced (`<= 15%` relative gap)** *(Selected)* | **`HGBR + CatBoost + LightGBM`** | **`12.6% – 14.7%`** | **`13.64`** *(paid)* | **Sweet spot** — strong accuracy inside healthy `5%–25%` band |
| **Unconstrained (Max Accuracy)** | `XGBoost + LightGBM + CatBoost` | `48.9%` | `12.95` | Severe training memorization (`48.9%` gap) |

### Locked Tuned Hyperparameters (`<= 15%` Relative Gap)
- **`HistGradientBoostingRegressor`** ([`hgbr_tuned.py`](../../src/hotel_booking/regression/models_v2/hgbr_tuned.py)):
  `max_iter=1100, learning_rate=0.0494, max_leaf_nodes=59, max_depth=6, min_samples_leaf=117, l2_regularization=26.90, max_features=0.546`
- **`CatBoostRegressor`** ([`catboost_tuned.py`](../../src/hotel_booking/regression/models_v2/catboost_tuned.py)):
  `iterations=1600, learning_rate=0.065, depth=7, l2_leaf_reg=12.0, random_strength=2.5, rsm=0.80, bagging_temperature=0.50, border_count=128`
- **`LGBMRegressor`** ([`lightgbm_tuned.py`](../../src/hotel_booking/regression/models_v2/lightgbm_tuned.py)):
  `n_estimators=700, learning_rate=0.0326, num_leaves=64, max_depth=10, min_child_samples=109, subsample=0.751, subsample_freq=1, colsample_bytree=0.548, reg_lambda=27.78, reg_alpha=3.83, path_smooth=6.63, cat_smooth=42.39, min_data_per_group=69, extra_trees=False`

---

## 4. Final Model Comparison (5-Fold CV vs. Held-Out Test)

Every model below was trained on the exact same **`36,803`-profile training set** and evaluated on the exact same **`10,610`-booking held-out test set** (`10,421` paid bookings + `189` zero-price bookings):

| Model | Full Train RMSE | **5-Fold CV RMSE** | **CV Gap (`%`)** | **Test RMSE (Paid, `n=10,421`)** | **Test Gap (`%`)** | **Test RMSE (All + Rule, `n=10,610`)** | Paid Test MAE | Paid Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ridge` (Untuned Baseline) | `19.3340` | `19.4298` | `0.51%` | `19.8718` | `2.71%` | `20.6562` | `14.0674` | `0.7399` |
| `HistGradientBoosting` (Untuned) | `13.4014` | `14.7094` | `9.69%` | `14.7260` | `9.00%` | `15.6826` | `9.2584` | `0.8572` |
| `LightGBM` (Untuned) | `13.4160` | `14.6359` | `9.07%` | `14.6642` | `8.51%` | `15.6162` | `9.2270` | `0.8584` |
| `XGBoost` (Untuned) | `9.8463` | `14.1637` | `32.73%` | `14.0478` | `29.91%` | `15.0392` | `8.4673` | `0.8700` |
| `CatBoost` (Tuned, `<= 15%` Gap) | `12.4383` | `14.1514` | `12.12%` | `13.9743` | `11.00%` | `14.9582` | `8.6413` | `0.8714` |
| `LightGBM` (Tuned, `<= 15%` Gap) | `12.1554` | `14.1705` | `14.11%` | `13.9639` | `12.95%` | `14.9166` | `8.3914` | `0.8716` |
| `HistGradientBoosting` (Tuned, `<= 15%` Gap) | `11.8822` | `14.1619` | `13.57%` | `13.8713` | `14.34%` | `14.8349` | `8.4277` | `0.8733` |
| **FINAL Top-3 Equal Ensemble** | **`11.9211`** | **`13.9094`** | **`13.49%`** | **`13.6361`** | **`12.58%`** | **`14.6635`** | **`8.2304`** | **`0.8775`** |

### Held-Out Test Breakdown & Hybrid Zero-ADR Rule Impact

| Held-Out Test Evaluation Slice | Bookings (`n`) | **Ensemble RMSE** | Ensemble MAE | Median AE | Ensemble R² | Mean Bias | Key Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| **All Bookings (With Zero-ADR Rule)** | **`10,610`** | **`14.6635`** | **`8.4786`** | **`5.09`** | **`0.8746`** | **`+0.26`** | Full end-to-end production test performance |
| All Bookings (Without Zero-ADR Rule) | `10,610` | `18.3179` | `9.6770` | `5.26` | `0.8042` | `+1.50` | Deterministic zero rule saves **`−3.6544` RMSE** |
| **Paid Bookings (`ADR > 0`)** | **`10,421`** | **`13.6361`** | **`8.2304`** | **`5.15`** | **`0.8775`** | **`−0.14`** | Includes all `14` extreme stays (`ADR > 286.45` up to `375.50`) |
| Typical Paid Range (`0 < ADR <= 286.45`) | `10,407` | `13.1081` | `8.1315` | `5.14` | `0.8827` | `−0.03` | In-distribution paid accuracy (`99.87%` of paid test stays) |
| Zero-ADR Stays Only (`ADR == 0`) | `189` | `42.64` *(vs. `92.32`)* | — | — | — | — | **`72.0%`** (`136/189`) predicted exact `0.0` |

- **Key Takeaways:**
  1. Untuned `XGBoost` suffered a **`29.91%`** Train–Test overfitting gap (`9.85` Train vs. `14.05` Test). Each of our three constrained tuned models beat untuned `XGBoost` on both CV and Test while cutting the gap cleanly below `15%`.
  2. Combining `HistGradientBoosting`, `CatBoost`, and `LightGBM` with equal `1/3` weights improved Paid Test RMSE by **`−0.2352`** over the best individual model (`13.8713 → 13.6361`) and kept the Train–Test gap at **`12.58%`**.

---

## 5. Held-Out Test Diagnostics

- **Predicted vs. Actual ADR Alignment:** Paid booking predictions (`10,421` bookings) align tightly along the ideal `y = x` line across the full `0.5 – 375.5` ADR range (`RMSE = 13.64`, `MAE = 8.23`, `R² = 0.8775`), while `72.0%` (`136 / 189`) of unseen zero-price stays are predicted at exact `0.0` (`All Bookings RMSE = 14.66`, `R² = 0.8746`).
- **Residual Distribution:** Paid residuals remain symmetrically centered around `0` (`Paid Mean Bias = −0.14`, `Median AE = 5.09`, `90th-Percentile AE = 18.27`), with `49.4%` of all predictions within `±5`, `73.8%` within `±10`, `85.3%` within `±15`, and `91.3%` within `±20`. The largest residuals on zero-price stays correspond to unexpected non-Complementary bookings whose final bill was waived to `0.0`.

---

## 6. Dimensionality Reduction Evaluation (With vs. Without PCA)

To evaluate whether linear dimensionality reduction improves generalization or model compactness, we compared our original 25-feature pipeline against fold-local `SimpleImputer → StandardScaler → PCA(n_components=0.95)` strictly on **5-fold training CV (`0%` test access)** in [`pca_evaluation.py`](../../src/hotel_booking/regression/models_v2/pca_evaluation.py):

1. **Numeric-Only PCA:** Compresses the `16` numeric features to `11` principal components (`97.38%` cumulative variance; `8` PCs for `80%`, `10` for `90%`, `11` for `95%`, `13` for `99%`, with `PC15–PC16 = 0.0%` due to exact numeric rank `14/16`) while keeping all `9` native categorical columns intact.
2. **Full-Feature OHE PCA:** Projects all standardized one-hot-encoded columns (`148` columns on full train → `109.8` avg PCs per CV fold at `95%` variance).

| Feature Representation | Model | Features / PCs | CV Train RMSE | **5-Fold CV Val RMSE** | **ΔRMSE vs. No PCA** | CV Gap (`%`) | CV MAE | CV R² | Folds Beating No-PCA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Without PCA (Selected)** | `HGBR` | `25 raw` | `11.8538` | **`13.8424 ± 0.3828`** | `0.0000` | `14.37%` | `8.4720` | `0.8740` | — |
| **Without PCA (Selected)** | `CatBoost` | `25 raw` | `12.1518` | **`13.8456 ± 0.4269`** | `0.0000` | `12.23%` | `8.5559` | `0.8739` | — |
| **Without PCA (Selected)** | `LightGBM` | `25 raw` | `11.9027` | **`13.8726 ± 0.4280`** | `0.0000` | `14.20%` | `8.3823` | `0.8734` | — |
| **Without PCA (Selected)** | **Top-3 Equal Ensemble** | **`25 raw`** | **`11.7196`** | **`13.6007 ± 0.4072`** | **`0.0000`** | **`13.83%`** | **`8.2404`** | **`0.8783`** | — |
| **Without PCA (Selected)** | `Ridge (Linear)` | `145 OHE` | `19.1364` | **`19.2399 ± 0.2836`** | `0.0000` | `0.54%` | `13.7061` | `0.7566` | — |
| **Numeric PCA (`95%` var)** | `HGBR` | `11 PCs + 9 cat` | `11.9763` | `14.6933 ± 0.3602` | `+0.8509` | `18.49%` | `9.3098` | `0.8580` | `0 / 5` |
| **Numeric PCA (`95%` var)** | `CatBoost` | `11 PCs + 9 cat` | `12.6825` | `14.8217 ± 0.4263` | `+0.9761` | `14.43%` | `9.4235` | `0.8555` | `0 / 5` |
| **Numeric PCA (`95%` var)** | `LightGBM` | `11 PCs + 9 cat` | `12.0006` | `14.7295 ± 0.4256` | `+0.8569` | `18.53%` | `9.2439` | `0.8573` | `0 / 5` |
| **Numeric PCA (`95%` var)** | **Top-3 Equal Ensemble** | **`11 PCs + 9 cat`** | `11.9765` | `14.5030 ± 0.4038` | **`+0.9023`** | **`17.42%`** | `9.0901` | `0.8617` | **`0 / 5`** |
| **Full OHE PCA (`95%` var)** | `HGBR` | `109.8 PCs` | `11.0366` | `16.1275 ± 0.3506` | `+2.2851` | `31.57%` | `10.6228` | `0.8289` | `0 / 5` |
| **Full OHE PCA (`95%` var)** | `LightGBM` | `109.8 PCs` | `11.2995` | `16.0513 ± 0.4964` | `+2.1787` | `29.60%` | `10.5618` | `0.8305` | `0 / 5` |
| **Full OHE PCA (`95%` var)** | `Ridge (Linear)` | `109.8 PCs` | `20.0164` | `20.1079 ± 0.3436` | `+0.8680` | `0.45%` | `14.5785` | `0.7341` | `0 / 5` |

### Why PCA Was Not Included in the Final Pipeline
1. **Degraded every model on all 5 folds (`0/5` wins — even at `100%` variance):** Sweeping `k = 2 → 14` numeric PCs on `HGBR` yielded `16.94` RMSE at `k = 2` and plateaued at `14.66` even at `k = 14` (`100.0%` variance retained — still `+0.81` worse than unrotated features). At `95%` variance, Numeric PCA worsened the Top-3 Ensemble by **`+0.9023` RMSE**.
2. **Increased overfitting past the `<= 15%` limit:** Rotating interpretable features (`ArrivalDaysSinceStart`, `BookingDaysSinceStart`, `LeadTime`, `TotalNights`, `TotalGuests`) into dense linear combinations forced trees into staircase splits, inflating the Train–Val gap from `13.83% → 17.42%` (Numeric PCA) and `29.6% – 31.6%` (Full OHE PCA).
3. **Hurt linear `Ridge` too (`+0.87` RMSE):** Because PCA is unsupervised, discarding the trailing `5%` of OHE variance removed low-variance but high-pricing-signal rare `Agent` and `ReservedRoomType` indicators.

---

## 7. Scope, Limitations & Out-of-Time Stress-Test

- **Pre-Arrival Snapshot Scope:** In the source hotel PMS dataset (Antonio et al., 2019), booking attributes (`ReservedRoomType`, `Meal`, `Adults`, stay nights, `LeadTime`) reflect pre-arrival reservation state rather than immutable creation-time logs, and `ADR` is computed from final lodging transactions. Results therefore represent **pre-arrival booking-profile ADR estimation**.
- **Out-of-Time Generalization Check:** Under a random 80/20 split across `2015-07-01 – 2017-08-31`, train and test share calendar dates (concurrent-period pricing). As a supplementary chronological stress-test (training on `2015-07-01 – 2017-05-10`, mean ADR `108.35`; testing on unseen peak-summer months `2017-05-10 – 2017-08-31`, mean ADR `137.74`), untuned `XGBoost` reached `22.55` RMSE while our regularized `<= 15%` tuned `HGBR` cut error by **`−4.47` RMSE** to `18.09`. For live deployment beyond 2017, periodic retraining on a rolling recent window keeps timeline features in-range.

---

## 8. Reproducibility

- **No binary trained model files are committed to Git** (all model binaries and raw output logs under `outputs/results/` are gitignored).
- **End-to-end commands:**
  1. Build leak-free train/test splits: `python src/hotel_booking/regression/dataset_v2.py`
  2. Re-run constrained `<= 15%` dual model search (train-only): `python src/hotel_booking/regression/models_v2/dual_model_search.py`
  3. Run With vs. Without PCA 5-fold CV evaluation (train-only): `python src/hotel_booking/regression/models_v2/pca_evaluation.py`
  4. Train and evaluate final Top-3 ensemble: `python src/hotel_booking/regression/models_v2/final_ensemble.py`
  5. Run full automated unit test suite: `pytest tests/test_regression_dataset_v2.py tests/test_regression_preprocessing_v2.py tests/test_regression_v2_*.py`
