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
| 12 | DetrendedXGBRegressor (Untuned) | baseline | gbdt | Chronological H2 (23f) | 27.5037 | 20.6781 | 14.9212 | 14.6217 | 0.7224 | 13.3400 |
| 13 | WeightedBlending (Ensemble) | ensemble | blending | Chronological H2 (23f) | 27.5054 | 23.6758 | 14.2515 | 16.8570 | 0.6360 | 13.3417 |
| 14 | LogXGBRegressor (Untuned) | baseline | gbdt | Chronological H2 (23f) | 27.5519 | 24.1200 | 14.3803 | 17.3208 | 0.6222 | 13.3882 |
| 15 | LogXGBTE100Regressor (Untuned) | baseline | gbdt | Chronological H2 (23f) | 27.7654 | 24.1975 | 14.5411 | 17.2569 | 0.6198 | 13.6017 |
| 16 | HuberRegressor (Tuned) | optimized | linear | Chronological H2 (23f) | 27.9614 | 24.5982 | 15.3713 | 17.8325 | 0.6071 | 13.7977 |
| 17 | HuberRegressor (Untuned) | baseline | linear | Chronological H2 (23f) | 27.9614 | 24.5982 | 15.3713 | 17.8325 | 0.6071 | 13.7977 |
| 18 | DetrendedXGBPHubRegressor (Untuned) | baseline | gbdt | Chronological H2 (23f) | 28.0035 | 20.6719 | 15.3060 | 14.4823 | 0.7225 | 13.8398 |
| 19 | StackingRegressor (Ensemble) | ensemble | stacking | Chronological H2 (23f) | 28.1322 | 21.4962 | 16.6048 | 15.3544 | 0.7000 | 13.9685 |
| 20 | XGBRegressor (Tuned) | optimized | gbdt | Chronological H2 (23f) | 28.1842 | 22.7730 | 15.0871 | 15.9420 | 0.6632 | 14.0205 |
| 21 | XGBRegressor (Untuned) | baseline | gbdt | Chronological H2 (23f) | 28.1842 | 22.7730 | 15.0871 | 15.9420 | 0.6632 | 14.0205 |
| 22 | LinearSVR (Tuned) | optimized | linear | Chronological H2 (23f) | 28.7295 | 24.4959 | 16.5912 | 17.7328 | 0.6104 | 14.5658 |
| 23 | LinearSVR (Untuned) | baseline | linear | Chronological H2 (23f) | 28.7295 | 24.4959 | 16.5912 | 17.7328 | 0.6104 | 14.5658 |
| 24 | Ridge (Untuned · H2) | baseline | linear | Chronological H2 (23f) | 29.0514 | 24.0590 | 17.9708 | 17.4903 | 0.6241 | 14.8877 |
| 25 | RandomForestRegressor (Untuned) | baseline | forest | Chronological H2 (23f) | 29.9418 | 27.4903 | 16.3949 | 20.3694 | 0.5093 | 15.7781 |
| 26 | TrendResidualRegressor (Untuned) | baseline | gbdt | Chronological H2 (23f) | 31.1040 | 26.6966 | 17.9654 | 19.0780 | 0.5372 | 16.9403 |
| 27 | MLPRegressor (Untuned) | baseline | neural | Chronological H2 (23f) | 32.4879 | 23.7546 | 19.2853 | 18.0453 | 0.6336 | 18.3242 |
| 28 | ElasticNet (Untuned) | baseline | linear | Chronological H2 (23f) | 34.2251 | 35.5777 | 20.9676 | 25.6624 | 0.1781 | 20.0614 |
| 29 | Lasso (Untuned) | baseline | linear | Chronological H2 (23f) | 34.9848 | 30.3556 | 24.2729 | 21.5827 | 0.4017 | 20.8211 |
| 30 | ExtraTreesRegressor (Untuned) | baseline | forest | Chronological H2 (23f) | 39.0865 | 28.0785 | 18.1115 | 20.6704 | 0.4881 | 24.9228 |
