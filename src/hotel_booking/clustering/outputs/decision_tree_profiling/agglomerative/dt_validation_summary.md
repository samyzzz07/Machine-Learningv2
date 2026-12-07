# Agglomerative (Optuna 4D) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `agglomerative` | **Feature Space:** `4D_Trial_A` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `6` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`92.21%`**, Macro-F1 = **`89.96%`**, Balanced Acc = **`89.69%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.8567`**, AMI = **`0.8497`**
- **Generalization Check (Train − Val Fidelity Gap):** `+0.57% pts` | **Weighted Val Leaf Purity:** `92.21%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.8096 | 0.8087 | 0.0009 | 0.594 | 0.7254 | 0.6667 | 0.7593 | 0.8123 | 80.87 |
| 3 | 3 | 8 | 0.9277 | 0.9221 | 0.0057 | 0.8996 | 0.9197 | 0.8969 | 0.8567 | 0.8497 | 92.21 |
| 4 | 4 | 16 | 0.9628 | 0.961 | 0.0019 | 0.9477 | 0.9596 | 0.9383 | 0.9271 | 0.9125 | 96.1 |
| 5 | 5 | 26 | 0.9703 | 0.9688 | 0.0015 | 0.9601 | 0.968 | 0.9548 | 0.9384 | 0.9257 | 96.88 |
| 6 | 6 | 29 | 0.9869 | 0.9859 | 0.0011 | 0.9816 | 0.9859 | 0.9824 | 0.9729 | 0.9599 | 98.59 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 2074 | 19.55 | 0.9995 | 0.974 | 0.9866 | C0 |
| 1 | C1 | 1090 | 10.27 | 0.7458 | 0.6083 | 0.67 | C1 |
| 2 | C2 | 2592 | 24.43 | 0.9151 | 0.9606 | 0.9373 | C2 |
| 3 | C3 | 2335 | 22.01 | 0.9186 | 0.9469 | 0.9325 | C3 |
| 4 | C4 | 1579 | 14.88 | 0.954 | 0.9715 | 0.9627 | C4 |
| 5 | C5 | 940 | 8.86 | 0.8973 | 0.9202 | 0.9086 | C5 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasWeekend | 0.2634 | 0.4546 | 0.0087 | 0.4526 |
| HasSpecialReq | 0.4937 | 0.4085 | 0.0068 | 0.352 |
| LeadTime | 0.2429 | 0.2162 | 0.0031 | 0.2886 |
| TotalNights | 0 | 0 | 0 | 0 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | C0 | 2021 | 19.05 | 99.95 | 116.75 | 21.87 | HasWeekend == 0 AND HasSpecialReq == 1 AND LeadTime > 1.50 |
| 10 | C1 | 523 | 4.93 | 76.29 | 103 | 19.12 | HasWeekend == 1 AND HasSpecialReq == 0 AND LeadTime <= 10.50 |
| 13 | C1 | 366 | 3.45 | 72.13 | 112.35 | 7.92 | HasWeekend == 1 AND HasSpecialReq == 1 AND LeadTime <= 7.50 |
| 14 | C2 | 2721 | 25.65 | 91.51 | 117.17 | 24 | HasWeekend == 1 AND HasSpecialReq == 1 AND LeadTime > 7.50 |
| 11 | C3 | 2407 | 22.69 | 91.86 | 108.21 | 46.16 | HasWeekend == 1 AND HasSpecialReq == 0 AND LeadTime > 10.50 |
| 4 | C4 | 1608 | 15.16 | 95.4 | 108.12 | 45.9 | HasWeekend == 0 AND HasSpecialReq == 0 AND LeadTime > 10.50 |
| 3 | C5 | 719 | 6.78 | 93.74 | 104.5 | 15.58 | HasWeekend == 0 AND HasSpecialReq == 0 AND LeadTime <= 10.50 |
| 6 | C5 | 245 | 2.31 | 77.96 | 97.72 | 7.35 | HasWeekend == 0 AND HasSpecialReq == 1 AND LeadTime <= 1.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasWeekend <= 0.50
|   |--- HasSpecialReq <= 0.50
|   |   |--- LeadTime <= 10.50
|   |   |   |--- class: 5
|   |   |--- LeadTime >  10.50
|   |   |   |--- class: 4
|   |--- HasSpecialReq >  0.50
|   |   |--- LeadTime <= 1.50
|   |   |   |--- class: 5
|   |   |--- LeadTime >  1.50
|   |   |   |--- class: 0
|--- HasWeekend >  0.50
|   |--- HasSpecialReq <= 0.50
|   |   |--- LeadTime <= 10.50
|   |   |   |--- class: 1
|   |   |--- LeadTime >  10.50
|   |   |   |--- class: 3
|   |--- HasSpecialReq >  0.50
|   |   |--- LeadTime <= 7.50
|   |   |   |--- class: 1
|   |   |--- LeadTime >  7.50
|   |   |   |--- class: 2
```
