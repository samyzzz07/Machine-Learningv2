# Classification Improvement Experimental Checklist

All experiments run in `experiments/classification_improvement/` using `RANDOM_SEED = 42` without touching original project files.

## Phase 1: Baseline Reproduction
- [x] Reproduce the current `main_pipeline.py` classification results (RF on 13 `RF_FEATURES` and HGB on 13 `HGB_FEATURES` + all 22 `H2_classification` features).
- [x] Record the exact dataset, row counts, class balance, and feature list.
- [x] Record the exact train/test split (`StratifiedGroupKFold(n_splits=5)` Fold 0) and verify zero group overlap.
- [x] Record all evaluation metrics (CV & Test ROC-AUC, PR-AUC, Accuracy, Precision, Recall, F1, Training Time, Inference Time).
- [x] Save baseline results to `results/baseline/`.

## Phase 2: Preprocessing & Feature Engineering Experiments
- [ ] Investigate missing values and compare imputation strategies. (PARTIAL: only counted missing values and used constant/median/mode fills; no imputation comparison was run.)
- [ ] Investigate outliers (`ADR == 0`, extreme `LeadTime`, `PreviousCancellations`). (NOT DONE: not run.)
- [x] Reassess removed columns in controlled tiers:
  - Tier 0: Original 13 `RF_FEATURES` (baseline).
  - Tier 0+: All 22 original `H2_classification` features.
  - Tier A: Strict Booking-Creation (+ `ADR`, `DepositType`, `has_company`, cyclical arrival dates).
  - Tier A (no `DepositType` ablation) & Tier A (no `arrival_days` ablation).
  - Tier B: Extended Booking-Time (Tier A + `TotalOfSpecialRequests`).
- [x] Compare categorical encoding methods (One-Hot vs. Target Encoding vs. Frequency Encoding vs. Ordinal).
- [ ] Compare scaling methods. (PARTIAL: only none vs. RobustScaler with HGB; difference 0.0002 is inside noise.)
- [x] Investigate high-cardinality features (`Agent`, `Country`, `Company`) and rare-category grouping (`min_frequency=10` vs `25`).
- [x] Test domain feature engineering (stay ratios, guest ratios, price-per-person, total revenue, cancellation history ratios, cyclical dates, estimated booking month).
- [x] Compare preprocessing configurations on CV ROC-AUC & PR-AUC and save results to `results/preprocessing_experiments/`.

## Phase 3: Model Comparison Experiments
Test at least 9 diverse classifiers on the winning Tier A (and Tier B) preprocessing pipeline using identical 5-fold `StratifiedGroupKFold` CV:
- [x] Logistic Regression
- [x] Decision Tree
- [x] Random Forest
- [x] Extra Trees
- [x] HistGradientBoosting
- [x] XGBoost
- [x] LightGBM
- [x] CatBoost
- [x] MLP Neural Network

## Phase 4: Feature Selection & Dimensionality Reduction
- [ ] Mutual Information feature ranking & subset evaluation.
- [ ] Permutation Importance (out-of-fold) & subset evaluation.
- [ ] Tree-based Feature Importance / `SelectFromModel`.
- [ ] PCA (evaluated separately on scaled numeric / encoded features, with variance analysis).
- [ ] LDA (1-component supervised projection for binary classification, evaluated separately).

## Phase 5: Hyperparameter Optimization
- [ ] Report missing `optuna` dependency before installing; provide Optuna script + controlled `RandomizedSearchCV` / Optuna optimization for top 3–4 candidate models.
- [ ] Define meaningful, bounded search spaces.
- [ ] Compare optimized models against defaults on CV.
- [ ] Record all parameters and results to `results/optimization/`.

## Phase 6: Ensemble Experiments
- [ ] Collect 5-fold out-of-fold (OOF) predicted probabilities from diverse top models.
- [ ] Soft Voting (equal weights).
- [ ] Weighted Blending (weights optimized strictly on OOF predictions via `scipy.optimize.minimize`).
- [ ] Stacking (meta-learner trained strictly on OOF predictions).
- [ ] Verify test set is never used to train the ensemble or select weights.

## Phase 7: Final Evaluation & Generalization Analysis
- [ ] Evaluate baseline, top individual models, and ensembles on the untouched 20% test set.
- [ ] Report Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, Confusion Matrix, Training Time, Inference Time.
- [ ] Classification threshold optimization (tuned strictly on OOF predictions for F1 / Youden's J, then applied to test set).
- [ ] Chronological holdout evaluation (`train < 2017-04-01`, `test >= 2017-04-01`) to test temporal generalization.
