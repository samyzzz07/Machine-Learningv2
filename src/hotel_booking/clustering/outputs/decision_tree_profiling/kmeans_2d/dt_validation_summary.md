# K-Means (2D PCA) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `kmeans_2d` | **Feature Space:** `2D_PCA` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `5` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`88.80%`**, Macro-F1 = **`87.26%`**, Balanced Acc = **`86.47%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.7695`**, AMI = **`0.7740`**
- **Generalization Check (Train − Val Fidelity Gap):** `-0.06% pts` | **Weighted Val Leaf Purity:** `88.80%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.7722 | 0.7723 | -0.0001 | 0.643 | 0.732 | 0.6818 | 0.6534 | 0.7057 | 77.23 |
| 3 | 3 | 8 | 0.8875 | 0.888 | -0.0006 | 0.8726 | 0.8872 | 0.8647 | 0.7695 | 0.774 | 88.8 |
| 4 | 4 | 16 | 0.9365 | 0.9369 | -0.0004 | 0.9323 | 0.9373 | 0.9332 | 0.8582 | 0.845 | 93.69 |
| 5 | 5 | 27 | 0.9685 | 0.967 | 0.0015 | 0.9644 | 0.9669 | 0.9638 | 0.9235 | 0.906 | 96.7 |
| 6 | 6 | 33 | 0.9788 | 0.978 | 0.0008 | 0.974 | 0.978 | 0.9768 | 0.9534 | 0.9344 | 97.8 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 1958 | 18.45 | 0.7822 | 0.8401 | 0.8101 | C0 |
| 1 | C1 | 2441 | 23.01 | 0.9694 | 0.8562 | 0.9093 | C1 |
| 2 | C2 | 2901 | 27.34 | 0.8902 | 0.981 | 0.9334 | C2 |
| 3 | C3 | 2208 | 20.81 | 0.9075 | 0.9284 | 0.9178 | C3 |
| 4 | C4 | 1102 | 10.39 | 0.8838 | 0.7178 | 0.7922 | C4 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasSpecialReq | 0.3588 | 0.4458 | 0.0081 | 0.4377 |
| TotalNights | 0.2299 | 0.2786 | 0.004 | 0.316 |
| HasWeekend | 0.4113 | 0.2446 | 0.008 | 0.2625 |
| LeadTime | 0 | 0 | 0 | 0 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | C0 | 1432 | 13.5 | 83.45 | 107.19 | 41.34 | HasSpecialReq == 0 AND HasWeekend == 0 AND TotalNights > 1.50 |
| 6 | C0 | 671 | 6.32 | 67.06 | 107.17 | 34.43 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights <= 2.50 |
| 10 | C1 | 1942 | 18.3 | 97.17 | 114.93 | 19.52 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights <= 3.50 |
| 13 | C1 | 214 | 2.02 | 94.86 | 115.12 | 16.36 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights <= 1.50 |
| 14 | C2 | 2873 | 27.08 | 92.69 | 116.71 | 22.52 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights > 1.50 |
| 11 | C2 | 324 | 3.05 | 56.48 | 113.31 | 25 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights > 3.50 |
| 7 | C3 | 2259 | 21.29 | 90.75 | 107.31 | 43.38 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights > 2.50 |
| 3 | C4 | 895 | 8.44 | 88.38 | 106.69 | 28.83 | HasSpecialReq == 0 AND HasWeekend == 0 AND TotalNights <= 1.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasSpecialReq <= 0.50
|   |--- HasWeekend <= 0.50
|   |   |--- TotalNights <= 1.50
|   |   |   |--- class: 4
|   |   |--- TotalNights >  1.50
|   |   |   |--- class: 0
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 2.50
|   |   |   |--- class: 0
|   |   |--- TotalNights >  2.50
|   |   |   |--- class: 3
|--- HasSpecialReq >  0.50
|   |--- HasWeekend <= 0.50
|   |   |--- TotalNights <= 3.50
|   |   |   |--- class: 1
|   |   |--- TotalNights >  3.50
|   |   |   |--- class: 2
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 1.50
|   |   |   |--- class: 1
|   |   |--- TotalNights >  1.50
|   |   |   |--- class: 2
```
