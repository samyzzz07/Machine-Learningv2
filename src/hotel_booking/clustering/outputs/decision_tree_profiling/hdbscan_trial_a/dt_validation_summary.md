# HDBSCAN (Optuna 4D) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `hdbscan_trial_a` | **Feature Space:** `4D_Trial_A` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `6` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`93.37%`**, Macro-F1 = **`91.38%`**, Balanced Acc = **`91.72%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.8909`**, AMI = **`0.8855`**
- **Generalization Check (Train − Val Fidelity Gap):** `+0.61% pts` | **Weighted Val Leaf Purity:** `93.37%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.7586 | 0.7619 | -0.0033 | 0.5697 | 0.6747 | 0.6667 | 0.7817 | 0.8532 | 76.19 |
| 3 | 3 | 8 | 0.9399 | 0.9337 | 0.0061 | 0.9138 | 0.9337 | 0.9172 | 0.8909 | 0.8855 | 93.37 |
| 4 | 4 | 13 | 0.9678 | 0.9645 | 0.0033 | 0.954 | 0.9644 | 0.9541 | 0.9416 | 0.9315 | 96.45 |
| 5 | 5 | 16 | 0.9958 | 0.9953 | 0.0005 | 0.9935 | 0.9953 | 0.9923 | 0.9919 | 0.9867 | 99.53 |
| 6 | 6 | 18 | 0.9958 | 0.9953 | 0.0005 | 0.9935 | 0.9953 | 0.9923 | 0.9919 | 0.9867 | 99.53 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 2249 | 21.2 | 0.9925 | 1 | 0.9962 | C0 |
| 1 | C1 | 2792 | 26.31 | 1 | 0.957 | 0.978 | C1 |
| 2 | C2 | 1399 | 13.19 | 0.8296 | 0.9428 | 0.8826 | C2 |
| 3 | C3 | 1083 | 10.21 | 0.799 | 0.7341 | 0.7652 | C3 |
| 4 | C4 | 1443 | 13.6 | 0.8703 | 1 | 0.9307 | C4 |
| 5 | C5 | 1644 | 15.49 | 1 | 0.8692 | 0.93 | C5 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasSpecialReq | 0.2556 | 0.4702 | 0.0076 | 0.4563 |
| HasWeekend | 0.4909 | 0.4088 | 0.008 | 0.3722 |
| TotalNights | 0.1764 | 0.1727 | 0.008 | 0.1934 |
| LeadTime | 0.0772 | 0.061 | 0.0014 | 0.0958 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | C0 | 2138 | 20.15 | 99.67 | 115.97 | 21 | HasSpecialReq == 1 AND HasWeekend == 0 AND LeadTime > 0.50 |
| 10 | C0 | 128 | 1.21 | 92.19 | 93.5 | 8.59 | HasSpecialReq == 1 AND HasWeekend == 0 AND LeadTime <= 0.50 |
| 7 | C1 | 2672 | 25.18 | 100 | 107.71 | 42.63 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights > 1.50 |
| 4 | C2 | 1590 | 14.99 | 82.96 | 107.99 | 45.91 | HasSpecialReq == 0 AND HasWeekend == 0 AND LeadTime > 11.50 |
| 3 | C3 | 737 | 6.95 | 89.15 | 104.86 | 16.28 | HasSpecialReq == 0 AND HasWeekend == 0 AND LeadTime <= 11.50 |
| 6 | C3 | 258 | 2.43 | 53.49 | 102.81 | 27.91 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights <= 1.50 |
| 14 | C4 | 1658 | 15.63 | 87.03 | 115.29 | 23.4 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights > 3.50 |
| 13 | C5 | 1429 | 13.47 | 100 | 118.12 | 20.57 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights <= 3.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasSpecialReq <= 0.50
|   |--- HasWeekend <= 0.50
|   |   |--- LeadTime <= 11.50
|   |   |   |--- class: 3
|   |   |--- LeadTime >  11.50
|   |   |   |--- class: 2
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 1.50
|   |   |   |--- class: 3
|   |   |--- TotalNights >  1.50
|   |   |   |--- class: 1
|--- HasSpecialReq >  0.50
|   |--- HasWeekend <= 0.50
|   |   |--- LeadTime <= 0.50
|   |   |   |--- class: 0
|   |   |--- LeadTime >  0.50
|   |   |   |--- class: 0
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 3.50
|   |   |   |--- class: 5
|   |   |--- TotalNights >  3.50
|   |   |   |--- class: 4
```
