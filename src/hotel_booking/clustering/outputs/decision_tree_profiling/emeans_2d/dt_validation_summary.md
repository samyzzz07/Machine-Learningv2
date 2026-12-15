# E-Means (2D PCA) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `emeans_2d` | **Feature Space:** `2D_PCA` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `5` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`88.41%`**, Macro-F1 = **`86.56%`**, Balanced Acc = **`85.69%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.7652`**, AMI = **`0.7705`**
- **Generalization Check (Train − Val Fidelity Gap):** `+0.36% pts` | **Weighted Val Leaf Purity:** `88.41%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.7725 | 0.7723 | 0.0002 | 0.643 | 0.732 | 0.6818 | 0.6534 | 0.7057 | 77.23 |
| 3 | 3 | 8 | 0.8877 | 0.8841 | 0.0036 | 0.8656 | 0.883 | 0.8569 | 0.7652 | 0.7705 | 88.41 |
| 4 | 4 | 16 | 0.9328 | 0.9338 | -0.001 | 0.9275 | 0.9342 | 0.9275 | 0.8535 | 0.8396 | 93.38 |
| 5 | 5 | 28 | 0.9699 | 0.9673 | 0.0026 | 0.9649 | 0.9671 | 0.9668 | 0.9239 | 0.9094 | 96.73 |
| 6 | 6 | 33 | 0.9785 | 0.978 | 0.0004 | 0.974 | 0.978 | 0.9768 | 0.9534 | 0.9344 | 97.8 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 2901 | 27.34 | 0.8902 | 0.981 | 0.9334 | C0 |
| 1 | C1 | 1102 | 10.39 | 0.8808 | 0.677 | 0.7655 | C1 |
| 2 | C2 | 2441 | 23.01 | 0.9694 | 0.8562 | 0.9093 | C2 |
| 3 | C3 | 1958 | 18.45 | 0.7662 | 0.8417 | 0.8021 | C3 |
| 4 | C4 | 2208 | 20.81 | 0.9075 | 0.9284 | 0.9178 | C4 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasSpecialReq | 0.3586 | 0.4436 | 0.0073 | 0.4358 |
| HasWeekend | 0.4115 | 0.2498 | 0.0083 | 0.2694 |
| TotalNights | 0.1401 | 0.2097 | 0.0036 | 0.1833 |
| LeadTime | 0.0898 | 0.0643 | 0.0012 | 0.1154 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | C0 | 2873 | 27.08 | 92.69 | 116.71 | 22.52 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights > 1.50 |
| 11 | C0 | 324 | 3.05 | 56.48 | 113.31 | 25 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights > 3.50 |
| 3 | C1 | 847 | 7.98 | 88.08 | 105.5 | 18.54 | HasSpecialReq == 0 AND HasWeekend == 0 AND LeadTime <= 16.50 |
| 10 | C2 | 1942 | 18.3 | 97.17 | 114.93 | 19.52 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights <= 3.50 |
| 13 | C2 | 214 | 2.02 | 94.86 | 115.12 | 16.36 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights <= 1.50 |
| 4 | C3 | 1480 | 13.95 | 80.95 | 107.85 | 46.82 | HasSpecialReq == 0 AND HasWeekend == 0 AND LeadTime > 16.50 |
| 6 | C3 | 671 | 6.32 | 67.06 | 107.17 | 34.43 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights <= 2.50 |
| 7 | C4 | 2259 | 21.29 | 90.75 | 107.31 | 43.38 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights > 2.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasSpecialReq <= 0.50
|   |--- HasWeekend <= 0.50
|   |   |--- LeadTime <= 16.50
|   |   |   |--- class: 1
|   |   |--- LeadTime >  16.50
|   |   |   |--- class: 3
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 2.50
|   |   |   |--- class: 3
|   |   |--- TotalNights >  2.50
|   |   |   |--- class: 4
|--- HasSpecialReq >  0.50
|   |--- HasWeekend <= 0.50
|   |   |--- TotalNights <= 3.50
|   |   |   |--- class: 2
|   |   |--- TotalNights >  3.50
|   |   |   |--- class: 0
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 1.50
|   |   |   |--- class: 2
|   |   |--- TotalNights >  1.50
|   |   |   |--- class: 0
```
