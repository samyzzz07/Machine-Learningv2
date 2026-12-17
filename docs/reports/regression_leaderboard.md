# Regression Leaderboard (ADR · € RMSE)

| rank | model_name | stage | model_family | primary_value | holdout_value | paid_test_mae | paid_test_r2 | delta_vs_best_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | V2FinalEnsemble (HGBR+CB+LGBM) | ensemble | stacking | 13.9094 | 13.6361 | 8.2304 | 0.8775 | -0.2543 |
| 2 | CatBoost (Tuned) | optimized | gbdt | 14.1514 | 13.9743 | 8.6413 | 0.8714 | -0.0123 |
| 3 | HistGradientBoosting (Tuned) | optimized | gbdt | 14.1619 | 13.8713 | 8.4277 | 0.8733 | -0.0018 |
| 4 | XGBoost (Untuned) | baseline | gbdt | 14.1637 | 14.0478 | 8.4673 | 0.8700 | 0.0000 |
| 5 | LightGBM (Tuned) | optimized | gbdt | 14.1705 | 13.9639 | 8.3914 | 0.8716 | 0.0068 |
| 6 | LightGBM (Untuned) | baseline | gbdt | 14.6359 | 14.6642 | 9.2270 | 0.8584 | 0.4722 |
| 7 | HistGradientBoosting (Untuned) | baseline | gbdt | 14.7094 | 14.7260 | 9.2584 | 0.8572 | 0.5457 |
| 8 | Ridge (Untuned Baseline) | baseline | linear | 19.4298 | 19.8718 | 14.0674 | 0.7399 | 5.2661 |
