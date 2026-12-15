# GMM (2D PCA) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `gmm_2d` | **Feature Space:** `2D_PCA` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `5` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`88.43%`**, Macro-F1 = **`86.63%`**, Balanced Acc = **`85.86%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.7634`**, AMI = **`0.7669`**
- **Generalization Check (Train − Val Fidelity Gap):** `+0.30% pts` | **Weighted Val Leaf Purity:** `88.43%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.7767 | 0.7779 | -0.0013 | 0.6471 | 0.7385 | 0.6851 | 0.6616 | 0.7147 | 77.79 |
| 3 | 3 | 8 | 0.8872 | 0.8843 | 0.003 | 0.8663 | 0.8837 | 0.8586 | 0.7634 | 0.7669 | 88.43 |
| 4 | 4 | 16 | 0.9362 | 0.9353 | 0.0009 | 0.9287 | 0.9358 | 0.9289 | 0.858 | 0.8451 | 93.53 |
| 5 | 5 | 25 | 0.9684 | 0.9653 | 0.0031 | 0.9637 | 0.9651 | 0.9663 | 0.9177 | 0.9082 | 96.53 |
| 6 | 6 | 29 | 0.9786 | 0.9779 | 0.0007 | 0.9743 | 0.9778 | 0.9776 | 0.9523 | 0.9348 | 97.79 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 2536 | 23.9 | 0.929 | 0.9085 | 0.9187 | C0 |
| 1 | C1 | 2229 | 21.01 | 0.9101 | 0.9224 | 0.9162 | C1 |
| 2 | C2 | 1079 | 10.17 | 0.883 | 0.6784 | 0.7673 | C2 |
| 3 | C3 | 2817 | 26.55 | 0.9192 | 0.9375 | 0.9283 | C3 |
| 4 | C4 | 1949 | 18.37 | 0.7603 | 0.8461 | 0.8009 | C4 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasSpecialReq | 0.3568 | 0.445 | 0.0074 | 0.4366 |
| HasWeekend | 0.418 | 0.3205 | 0.0105 | 0.3213 |
| TotalNights | 0.1359 | 0.1442 | 0.0034 | 0.1299 |
| LeadTime | 0.0892 | 0.0637 | 0.0013 | 0.1163 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | C0 | 1942 | 18.3 | 99.02 | 114.93 | 19.52 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights <= 3.50 |
| 11 | C0 | 324 | 3.05 | 53.09 | 113.31 | 25 | HasSpecialReq == 1 AND HasWeekend == 0 AND TotalNights > 3.50 |
| 13 | C0 | 214 | 2.02 | 97.66 | 115.12 | 16.36 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights <= 1.50 |
| 7 | C1 | 2259 | 21.29 | 91.01 | 107.31 | 43.38 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights > 2.50 |
| 3 | C2 | 829 | 7.81 | 88.3 | 105.71 | 17.85 | HasSpecialReq == 0 AND HasWeekend == 0 AND LeadTime <= 15.50 |
| 14 | C3 | 2873 | 27.08 | 91.92 | 116.71 | 22.52 | HasSpecialReq == 1 AND HasWeekend == 1 AND TotalNights > 1.50 |
| 4 | C4 | 1498 | 14.12 | 80.64 | 107.71 | 46.86 | HasSpecialReq == 0 AND HasWeekend == 0 AND LeadTime > 15.50 |
| 6 | C4 | 671 | 6.32 | 65.72 | 107.17 | 34.43 | HasSpecialReq == 0 AND HasWeekend == 1 AND TotalNights <= 2.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasSpecialReq <= 0.50
|   |--- HasWeekend <= 0.50
|   |   |--- LeadTime <= 15.50
|   |   |   |--- class: 2
|   |   |--- LeadTime >  15.50
|   |   |   |--- class: 4
|   |--- HasWeekend >  0.50
|   |   |--- TotalNights <= 2.50
|   |   |   |--- class: 4
|   |   |--- TotalNights >  2.50
|   |   |   |--- class: 1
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
|   |   |   |--- class: 3
```
