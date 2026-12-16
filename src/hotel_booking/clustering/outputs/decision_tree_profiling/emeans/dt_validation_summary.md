# E-Means (Optuna 4D) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `emeans` | **Feature Space:** `4D_Trial_A` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `7` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`91.40%`**, Macro-F1 = **`86.00%`**, Balanced Acc = **`85.89%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.8682`**, AMI = **`0.8528`**
- **Generalization Check (Train − Val Fidelity Gap):** `+0.38% pts` | **Weighted Val Leaf Purity:** `91.40%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.7598 | 0.7549 | 0.0048 | 0.49 | 0.6507 | 0.5714 | 0.6859 | 0.7565 | 75.49 |
| 3 | 3 | 8 | 0.9179 | 0.914 | 0.0038 | 0.86 | 0.9071 | 0.8589 | 0.8682 | 0.8528 | 91.4 |
| 4 | 4 | 16 | 0.9594 | 0.955 | 0.0044 | 0.9411 | 0.9539 | 0.9354 | 0.9194 | 0.9036 | 95.5 |
| 5 | 5 | 26 | 0.9793 | 0.9782 | 0.001 | 0.9699 | 0.9781 | 0.9655 | 0.9609 | 0.9457 | 97.82 |
| 6 | 6 | 30 | 0.9793 | 0.9782 | 0.001 | 0.9699 | 0.9781 | 0.9655 | 0.9609 | 0.9457 | 97.82 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 2549 | 24.02 | 0.9286 | 0.9698 | 0.9488 | C0 |
| 1 | C1 | 560 | 5.28 | 0.6766 | 0.8107 | 0.7376 | C1 |
| 2 | C2 | 1786 | 16.83 | 0.9492 | 0.9838 | 0.9662 | C2 |
| 3 | C3 | 1205 | 11.36 | 0.9389 | 0.8548 | 0.8949 | C3 |
| 4 | C4 | 2073 | 19.54 | 0.9177 | 1 | 0.9571 | C4 |
| 5 | C5 | 1602 | 15.1 | 0.9508 | 0.9763 | 0.9634 | C5 |
| 6 | C6 | 835 | 7.87 | 0.8188 | 0.4168 | 0.5524 | C6 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasWeekend | 0.2401 | 0.4494 | 0.0116 | 0.4329 |
| HasSpecialReq | 0.4272 | 0.3881 | 0.0078 | 0.3127 |
| LeadTime | 0.2348 | 0.1914 | 0.0027 | 0.23 |
| TotalNights | 0.0979 | 0.1034 | 0.0023 | 0.1203 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | C0 | 2662 | 25.09 | 92.86 | 117.05 | 24.08 | HasWeekend == 1 AND HasSpecialReq == 1 AND LeadTime > 9.50 |
| 10 | C1 | 671 | 6.32 | 67.66 | 107.17 | 34.43 | HasWeekend == 1 AND HasSpecialReq == 0 AND TotalNights <= 2.50 |
| 7 | C2 | 1851 | 17.45 | 94.92 | 116.52 | 23.23 | HasWeekend == 0 AND HasSpecialReq == 1 AND LeadTime > 4.50 |
| 3 | C3 | 682 | 6.43 | 94.43 | 104.11 | 14.37 | HasWeekend == 0 AND HasSpecialReq == 0 AND LeadTime <= 8.50 |
| 6 | C3 | 415 | 3.91 | 93.01 | 106.56 | 7.23 | HasWeekend == 0 AND HasSpecialReq == 1 AND LeadTime <= 4.50 |
| 11 | C4 | 2259 | 21.29 | 91.77 | 107.31 | 43.38 | HasWeekend == 1 AND HasSpecialReq == 0 AND TotalNights > 2.50 |
| 4 | C5 | 1645 | 15.5 | 95.08 | 108.2 | 45.71 | HasWeekend == 0 AND HasSpecialReq == 0 AND LeadTime > 8.50 |
| 13 | C6 | 425 | 4.01 | 81.88 | 113.79 | 9.65 | HasWeekend == 1 AND HasSpecialReq == 1 AND LeadTime <= 9.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasWeekend <= 0.50
|   |--- HasSpecialReq <= 0.50
|   |   |--- LeadTime <= 8.50
|   |   |   |--- class: 3
|   |   |--- LeadTime >  8.50
|   |   |   |--- class: 5
|   |--- HasSpecialReq >  0.50
|   |   |--- LeadTime <= 4.50
|   |   |   |--- class: 3
|   |   |--- LeadTime >  4.50
|   |   |   |--- class: 2
|--- HasWeekend >  0.50
|   |--- HasSpecialReq <= 0.50
|   |   |--- TotalNights <= 2.50
|   |   |   |--- class: 1
|   |   |--- TotalNights >  2.50
|   |   |   |--- class: 4
|   |--- HasSpecialReq >  0.50
|   |   |--- LeadTime <= 9.50
|   |   |   |--- class: 6
|   |   |--- LeadTime >  9.50
|   |   |   |--- class: 0
```
