# K-Means (Optuna 4D) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `kmeans` | **Feature Space:** `4D_Trial_A` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `6` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`93.36%`**, Macro-F1 = **`91.42%`**, Balanced Acc = **`90.97%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.8752`**, AMI = **`0.8589`**
- **Generalization Check (Train − Val Fidelity Gap):** `+0.45% pts` | **Weighted Val Leaf Purity:** `93.36%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.7968 | 0.7944 | 0.0024 | 0.5866 | 0.7048 | 0.6667 | 0.7405 | 0.7954 | 79.44 |
| 3 | 3 | 8 | 0.938 | 0.9336 | 0.0045 | 0.9142 | 0.9324 | 0.9097 | 0.8752 | 0.8589 | 93.36 |
| 4 | 4 | 16 | 0.9519 | 0.9491 | 0.0027 | 0.9339 | 0.948 | 0.9278 | 0.9045 | 0.8835 | 94.91 |
| 5 | 5 | 26 | 0.9783 | 0.9776 | 0.0007 | 0.9714 | 0.9774 | 0.9692 | 0.9552 | 0.9394 | 97.76 |
| 6 | 6 | 31 | 0.9835 | 0.9831 | 0.0004 | 0.9787 | 0.9832 | 0.9792 | 0.967 | 0.9523 | 98.31 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 1602 | 15.1 | 0.9508 | 0.9763 | 0.9634 | C0 |
| 1 | C1 | 976 | 9.2 | 0.7885 | 0.7182 | 0.7517 | C1 |
| 2 | C2 | 2389 | 22.52 | 0.9518 | 0.959 | 0.9554 | C2 |
| 3 | C3 | 2652 | 25 | 0.9416 | 0.9661 | 0.9537 | C3 |
| 4 | C4 | 1205 | 11.36 | 0.9389 | 0.8548 | 0.8949 | C4 |
| 5 | C5 | 1786 | 16.83 | 0.9492 | 0.9838 | 0.9662 | C5 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasWeekend | 0.2532 | 0.4586 | 0.0095 | 0.461 |
| HasSpecialReq | 0.4585 | 0.3929 | 0.0069 | 0.3293 |
| LeadTime | 0.2883 | 0.247 | 0.0044 | 0.3141 |
| TotalNights | 0 | 0 | 0 | 0 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | C0 | 1645 | 15.5 | 95.08 | 108.2 | 45.71 | HasWeekend == 0 AND HasSpecialReq == 0 AND LeadTime > 8.50 |
| 10 | C1 | 523 | 4.93 | 81.26 | 103 | 19.12 | HasWeekend == 1 AND HasSpecialReq == 0 AND LeadTime <= 10.50 |
| 13 | C1 | 366 | 3.45 | 75.41 | 112.35 | 7.92 | HasWeekend == 1 AND HasSpecialReq == 1 AND LeadTime <= 7.50 |
| 11 | C2 | 2407 | 22.69 | 95.18 | 108.21 | 46.16 | HasWeekend == 1 AND HasSpecialReq == 0 AND LeadTime > 10.50 |
| 14 | C3 | 2721 | 25.65 | 94.16 | 117.17 | 24 | HasWeekend == 1 AND HasSpecialReq == 1 AND LeadTime > 7.50 |
| 3 | C4 | 682 | 6.43 | 94.43 | 104.11 | 14.37 | HasWeekend == 0 AND HasSpecialReq == 0 AND LeadTime <= 8.50 |
| 6 | C4 | 415 | 3.91 | 93.01 | 106.56 | 7.23 | HasWeekend == 0 AND HasSpecialReq == 1 AND LeadTime <= 4.50 |
| 7 | C5 | 1851 | 17.45 | 94.92 | 116.52 | 23.23 | HasWeekend == 0 AND HasSpecialReq == 1 AND LeadTime > 4.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasWeekend <= 0.50
|   |--- HasSpecialReq <= 0.50
|   |   |--- LeadTime <= 8.50
|   |   |   |--- class: 4
|   |   |--- LeadTime >  8.50
|   |   |   |--- class: 0
|   |--- HasSpecialReq >  0.50
|   |   |--- LeadTime <= 4.50
|   |   |   |--- class: 4
|   |   |--- LeadTime >  4.50
|   |   |   |--- class: 5
|--- HasWeekend >  0.50
|   |--- HasSpecialReq <= 0.50
|   |   |--- LeadTime <= 10.50
|   |   |   |--- class: 1
|   |   |--- LeadTime >  10.50
|   |   |   |--- class: 2
|   |--- HasSpecialReq >  0.50
|   |   |--- LeadTime <= 7.50
|   |   |   |--- class: 1
|   |   |--- LeadTime >  7.50
|   |   |   |--- class: 3
```
