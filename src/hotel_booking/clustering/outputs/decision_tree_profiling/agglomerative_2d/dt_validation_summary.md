# Agglomerative (2D PCA) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `agglomerative_2d` | **Feature Space:** `2D_PCA` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `5` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`88.74%`**, Macro-F1 = **`87.32%`**, Balanced Acc = **`86.56%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.7673`**, AMI = **`0.7722`**
- **Generalization Check (Train − Val Fidelity Gap):** `-0.11% pts` | **Weighted Val Leaf Purity:** `88.74%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.7562 | 0.7554 | 0.0008 | 0.63 | 0.7144 | 0.6715 | 0.631 | 0.6955 | 75.54 |
| 3 | 3 | 8 | 0.8863 | 0.8874 | -0.0011 | 0.8732 | 0.8859 | 0.8656 | 0.7673 | 0.7722 | 88.74 |
| 4 | 4 | 16 | 0.9256 | 0.9232 | 0.0024 | 0.9188 | 0.9222 | 0.9199 | 0.829 | 0.8291 | 92.32 |
| 5 | 5 | 25 | 0.9762 | 0.9739 | 0.0024 | 0.9706 | 0.9738 | 0.971 | 0.9419 | 0.9226 | 97.39 |
| 6 | 6 | 31 | 0.9785 | 0.976 | 0.0026 | 0.9731 | 0.976 | 0.9757 | 0.9461 | 0.9279 | 97.6 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 3003 | 28.3 | 0.9055 | 0.964 | 0.9339 | C0 |
| 1 | C1 | 2099 | 19.78 | 0.815 | 0.8166 | 0.8158 | C1 |
| 2 | C2 | 2339 | 22.05 | 0.9448 | 0.8709 | 0.9063 | C2 |
| 3 | C3 | 2049 | 19.31 | 0.8703 | 0.9595 | 0.9127 | C3 |
| 4 | C4 | 1120 | 10.56 | 0.8972 | 0.717 | 0.797 | C4 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasSpecialReq | 0.364 | 0.444 | 0.0085 | 0.4369 |
| TotalNights | 0.2469 | 0.2796 | 0.0037 | 0.3182 |
| HasWeekend | 0.3891 | 0.2366 | 0.0073 | 0.2572 |
| LeadTime | 0 | 0 | 0 | 0 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | C0 | 2873 | 27.08 | 93.77 | 116.71 | 22.52 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights > 1.50 |
| 11 | C0 | 324 | 3.05 | 62.04 | 113.31 | 25 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights > 3.50 |
| 4 | C1 | 1432 | 13.5 | 83.87 | 107.19 | 41.34 | HasSpecialReq == 0 AND HasWeekend == 0 AND TotalNights > 1.50 |
| 6 | C1 | 671 | 6.32 | 76.45 | 107.17 | 34.43 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights <= 2.50 |
| 10 | C2 | 1942 | 18.3 | 94.8 | 114.93 | 19.52 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights <= 3.50 |
| 13 | C2 | 214 | 2.02 | 91.59 | 115.12 | 16.36 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights <= 1.50 |
| 7 | C3 | 2259 | 21.29 | 87.03 | 107.31 | 43.38 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights > 2.50 |
| 3 | C4 | 895 | 8.44 | 89.72 | 106.69 | 28.83 | HasSpecialReq == 0 AND HasWeekend == 0 AND TotalNights <= 1.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasSpecialReq <= 0.50
|   |--- HasWeekend <= 0.50
|   |   |--- TotalNights <= 1.50
|   |   |   |--- class: 4
|   |   |--- TotalNights >  1.50
|   |   |   |--- class: 1
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 2.50
|   |   |   |--- class: 1
|   |   |--- TotalNights >  2.50
|   |   |   |--- class: 3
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
