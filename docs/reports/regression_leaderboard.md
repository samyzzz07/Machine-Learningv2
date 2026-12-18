# Regression Leaderboard (ADR · € RMSE)

> **Note on evaluation protocols:** `V2 Paid 80/20 (17f)` models are scored on deduplicated paid bookings (`ADR <= 286.45` in training, 5-fold CV). `Chronological H2 (23f)` models (imported from `mlartifacts` / `exp1_final_promoted`) were trained and evaluated on a chronological summer-2017 holdout including raw extreme ADR outliers (explaining their higher raw RMSE vs. `rmse_core_cv` and `cv_mae`).

| rank | model_name | stage | model_family | eval_protocol | primary_value | holdout_value | cv_mae | paid_test_mae | paid_test_r2 | delta_vs_best_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | V2FinalEnsemble (HGBR+CB+LGBM) | ensemble | stacking | V2 Paid 80/20 (17f) | 13.9094 | 13.6361 | — | 8.2304 | 0.8775 | -0.2543 |
| 2 | CatBoost (Tuned) | optimized | gbdt | V2 Paid 80/20 (17f) | 14.1514 | 13.9743 | — | 8.6413 | 0.8714 | -0.0123 |
| 3 | HistGradientBoosting (Tuned) | optimized | gbdt | V2 Paid 80/20 (17f) | 14.1619 | 13.8713 | — | 8.4277 | 0.8733 | -0.0018 |
| 4 | XGBoost (Untuned) | baseline | gbdt | V2 Paid 80/20 (17f) | 14.1637 | 14.0478 | — | 8.4673 | 0.8700 | 0.0000 |
| 5 | LightGBM (Tuned) | optimized | gbdt | V2 Paid 80/20 (17f) | 14.1705 | 13.9639 | — | 8.3914 | 0.8716 | 0.0068 |
| 6 | LightGBM (Untuned) | baseline | gbdt | V2 Paid 80/20 (17f) | 14.6359 | 14.6642 | — | 9.2270 | 0.8584 | 0.4722 |
| 7 | HistGradientBoosting (Untuned) | baseline | gbdt | V2 Paid 80/20 (17f) | 14.7094 | 14.7260 | — | 9.2584 | 0.8572 | 0.5457 |
| 8 | Ridge (Untuned Baseline) | baseline | linear | V2 Paid 80/20 (17f) | 19.4298 | 19.8718 | — | 14.0674 | 0.7399 | 5.2661 |
| 9 | MedianVotingRegressor (Ensemble) | ensemble | voting | Chronological H2 (23f) | 26.9167 | 21.9683 | 14.0042 | 15.4493 | 0.6866 | 12.7530 |
| 10 | TrimmedMeanVotingRegressor (Ensemble) | ensemble | voting | Chronological H2 (23f) | 27.0295 | 22.5470 | 13.9865 | 15.9135 | 0.6699 | 12.8658 |
| 11 | VotingRegressor (Ensemble) | ensemble | voting | Chronological H2 (23f) | 27.1273 | 21.7714 | 14.1843 | 15.3171 | 0.6922 | 12.9636 |
| 12 | WeightedBlending (Ensemble) | ensemble | blending | Chronological H2 (23f) | 27.5054 | 23.6758 | 14.2515 | 16.8570 | 0.6360 | 13.3417 |
| 13 | HuberRegressor (Tuned) | optimized | linear | Chronological H2 (23f) | 27.9614 | 24.5982 | 15.3713 | 17.8325 | 0.6071 | 13.7977 |
| 14 | StackingRegressor (Ensemble) | ensemble | stacking | Chronological H2 (23f) | 28.1322 | 21.4962 | 16.6048 | 15.3544 | 0.7000 | 13.9685 |
| 15 | XGBRegressor (Tuned) | optimized | gbdt | Chronological H2 (23f) | 28.1842 | 22.7730 | 15.0871 | 15.9420 | 0.6632 | 14.0205 |
| 16 | LinearSVR (Tuned) | optimized | linear | Chronological H2 (23f) | 28.7295 | 24.4959 | 16.5912 | 17.7328 | 0.6104 | 14.5658 |
