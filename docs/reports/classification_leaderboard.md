# Classification Leaderboard (Compiled from Curated JSON Artifacts)

> Ranked by cross-validation ROC-AUC (higher is better). Additional baseline/PCA CSV rows can be merged once raw CSV files are added.

| rank | model_name | stage | model_family | primary_value | holdout_value | gap_pp | delta_vs_best_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Exp 10 - Enhanced All Five | ensemble | stacking | 0.8817 | 0.8792 | 1.5599 | 0.0153 |
| 2 | Exp 4 - HGB + RF + NN (Historical 1.5pp) | ensemble | stacking | 0.8811 | — | 1.4351 | 0.0147 |
| 3 | HGB (Tuned) | optimized | gbdt | 0.8803 | 0.8770 | 1.4327 | 0.0139 |
| 4 | RF (Orig + OOF-LDA) | optimized | forest | 0.8753 | — | 1.8000 | 0.0089 |
| 5 | RF (Tuned) | optimized | forest | 0.8736 | — | 1.3945 | 0.0072 |
| 6 | NN (Tuned) | optimized | neural | 0.8697 | — | 1.4617 | 0.0032 |
| 7 | NN (Baseline) | baseline | neural | 0.8664 | — | 1.1942 | 0.0000 |
| 8 | SVM (Tuned) | optimized | svm | 0.8558 | — | 1.3334 | -0.0106 |
| 9 | LR (Tuned) | optimized | linear | 0.8231 | — | 0.4300 | -0.0433 |
