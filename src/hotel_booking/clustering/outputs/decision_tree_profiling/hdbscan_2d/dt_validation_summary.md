# HDBSCAN (2D PCA) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `hdbscan_2d` | **Feature Space:** `2D_PCA` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `4` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`92.66%`**, Macro-F1 = **`92.64%`**, Balanced Acc = **`92.64%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.8191`**, AMI = **`0.8195`**
- **Generalization Check (Train − Val Fidelity Gap):** `+0.16% pts` | **Weighted Val Leaf Purity:** `92.66%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.884 | 0.8858 | -0.0018 | 0.885 | 0.8853 | 0.8844 | 0.7319 | 0.7521 | 88.58 |
| 3 | 3 | 8 | 0.9282 | 0.9266 | 0.0016 | 0.9264 | 0.9265 | 0.9264 | 0.8191 | 0.8195 | 92.66 |
| 4 | 4 | 16 | 0.9624 | 0.9637 | -0.0013 | 0.9637 | 0.9637 | 0.9634 | 0.9068 | 0.8881 | 96.37 |
| 5 | 5 | 22 | 0.972 | 0.9728 | -0.0008 | 0.9727 | 0.9727 | 0.9721 | 0.9294 | 0.9138 | 97.28 |
| 6 | 6 | 24 | 0.9892 | 0.9898 | -0.0006 | 0.9898 | 0.9898 | 0.9897 | 0.9732 | 0.9596 | 98.98 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 2530 | 23.85 | 0.9282 | 0.9099 | 0.919 | C0 |
| 1 | C1 | 2823 | 26.61 | 0.9206 | 0.9369 | 0.9287 | C1 |
| 2 | C2 | 2610 | 24.6 | 0.8845 | 0.9858 | 0.9324 | C2 |
| 3 | C3 | 2647 | 24.95 | 0.9842 | 0.8731 | 0.9253 | C3 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasSpecialReq | 0.3935 | 0.4698 | 0.0083 | 0.4701 |
| HasWeekend | 0.4659 | 0.2608 | 0.0091 | 0.259 |
| TotalNights | 0.1406 | 0.1816 | 0.0052 | 0.1852 |
| LeadTime | 0 | 0 | 0 | 0 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | C0 | 1942 | 18.3 | 99.02 | 114.93 | 19.52 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights <= 3.50 |
| 11 | C0 | 324 | 3.05 | 52.78 | 113.31 | 25 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights > 3.50 |
| 13 | C0 | 214 | 2.02 | 97.2 | 115.12 | 16.36 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights <= 1.50 |
| 14 | C1 | 2873 | 27.08 | 92.06 | 116.71 | 22.52 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights > 1.50 |
| 7 | C2 | 2672 | 25.18 | 91.92 | 107.71 | 42.63 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights > 1.50 |
| 4 | C2 | 237 | 2.23 | 49.37 | 102.79 | 40.93 | HasSpecialReq == 0 AND HasWeekend == 0 AND TotalNights > 3.50 |
| 3 | C3 | 2090 | 19.7 | 98.8 | 107.48 | 36.03 | HasSpecialReq == 0 AND HasWeekend == 0 AND TotalNights <= 3.50 |
| 6 | C3 | 258 | 2.43 | 95.35 | 102.81 | 27.91 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights <= 1.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasSpecialReq <= 0.50
|   |--- HasWeekend <= 0.50
|   |   |--- TotalNights <= 3.50
|   |   |   |--- class: 3
|   |   |--- TotalNights >  3.50
|   |   |   |--- class: 2
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 1.50
|   |   |   |--- class: 3
|   |   |--- TotalNights >  1.50
|   |   |   |--- class: 2
|--- HasSpecialReq >  0.50
|   |--- HasWeekend <= 0.50
|   |   |--- TotalNights <= 3.50
|   |   |   |--- class: 0
|   |   |--- TotalNights >  3.50
|   |   |   |--- class: 0
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 1.50
|   |   |   |--- class: 0
|   |   |--- TotalNights >  1.50
|   |   |   |--- class: 1
```
