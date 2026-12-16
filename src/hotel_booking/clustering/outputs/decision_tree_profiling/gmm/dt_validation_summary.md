# GMM (Optuna 4D) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `gmm` | **Feature Space:** `4D_Trial_A` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `8` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`95.50%`**, Macro-F1 = **`93.71%`**, Balanced Acc = **`93.17%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.9200`**, AMI = **`0.9111`**
- **Generalization Check (Train − Val Fidelity Gap):** `+0.36% pts` | **Weighted Val Leaf Purity:** `95.50%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.7643 | 0.7602 | 0.0041 | 0.4287 | 0.6581 | 0.5 | 0.7349 | 0.8359 | 76.02 |
| 3 | 3 | 8 | 0.9587 | 0.955 | 0.0036 | 0.9371 | 0.9547 | 0.9317 | 0.92 | 0.9111 | 95.5 |
| 4 | 4 | 16 | 0.9606 | 0.9582 | 0.0024 | 0.9414 | 0.958 | 0.9369 | 0.9258 | 0.9151 | 95.82 |
| 5 | 5 | 27 | 0.9715 | 0.968 | 0.0036 | 0.9562 | 0.9683 | 0.964 | 0.9404 | 0.932 | 96.8 |
| 6 | 6 | 31 | 0.9715 | 0.968 | 0.0036 | 0.9562 | 0.9683 | 0.964 | 0.9404 | 0.932 | 96.8 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 2455 | 23.14 | 0.9766 | 0.9878 | 0.9822 | C0 |
| 1 | C1 | 702 | 6.62 | 0.9587 | 0.8917 | 0.924 | C1 |
| 2 | C2 | 659 | 6.21 | 0.848 | 0.8209 | 0.8342 | C2 |
| 3 | C3 | 708 | 6.67 | 0.943 | 0.9576 | 0.9502 | C3 |
| 4 | C4 | 1619 | 15.26 | 0.9813 | 0.9747 | 0.978 | C4 |
| 5 | C5 | 1564 | 14.74 | 0.9529 | 0.9827 | 0.9676 | C5 |
| 6 | C6 | 2428 | 22.88 | 0.9518 | 0.96 | 0.9559 | C6 |
| 7 | C7 | 475 | 4.48 | 0.9329 | 0.8779 | 0.9046 | C7 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| HasSpecialReq | 0.22 | 0.482 | 0.008 | 0.4718 |
| HasWeekend | 0.4157 | 0.4674 | 0.0084 | 0.4736 |
| LeadTime | 0.3644 | 0.3086 | 0.0073 | 0.435 |
| TotalNights | 0 | 0 | 0 | 0 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | C0 | 2483 | 23.4 | 97.66 | 108 | 46.36 | HasSpecialReq == 0 AND HasWeekend == 1 AND LeadTime > 7.50 |
| 10 | C1 | 653 | 6.15 | 95.87 | 110.51 | 9.95 | HasSpecialReq == 1 AND HasWeekend == 0 AND LeadTime <= 11.50 |
| 13 | C2 | 638 | 6.01 | 84.8 | 118.46 | 12.38 | HasSpecialReq == 1 AND HasWeekend == 1 AND LeadTime <= 16.50 |
| 3 | C3 | 719 | 6.78 | 94.3 | 104.5 | 15.58 | HasSpecialReq == 0 AND HasWeekend == 0 AND LeadTime <= 10.50 |
| 4 | C4 | 1608 | 15.16 | 98.13 | 108.12 | 45.9 | HasSpecialReq == 0 AND HasWeekend == 0 AND LeadTime > 10.50 |
| 11 | C5 | 1613 | 15.2 | 95.29 | 116.39 | 24.49 | HasSpecialReq == 1 AND HasWeekend == 0 AND LeadTime > 11.50 |
| 14 | C6 | 2449 | 23.08 | 95.18 | 116.11 | 24.62 | HasSpecialReq == 1 AND HasWeekend == 1 AND LeadTime > 16.50 |
| 6 | C7 | 447 | 4.21 | 93.29 | 103.27 | 13.42 | HasSpecialReq == 0 AND HasWeekend == 1 AND LeadTime <= 7.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- HasSpecialReq <= 0.50
|   |--- HasWeekend <= 0.50
|   |   |--- LeadTime <= 10.50
|   |   |   |--- class: 3
|   |   |--- LeadTime >  10.50
|   |   |   |--- class: 4
|   |--- HasWeekend >  0.50
|   |   |--- LeadTime <= 7.50
|   |   |   |--- class: 7
|   |   |--- LeadTime >  7.50
|   |   |   |--- class: 0
|--- HasSpecialReq >  0.50
|   |--- HasWeekend <= 0.50
|   |   |--- LeadTime <= 11.50
|   |   |   |--- class: 1
|   |   |--- LeadTime >  11.50
|   |   |   |--- class: 5
|   |--- HasWeekend >  0.50
|   |   |--- LeadTime <= 16.50
|   |   |   |--- class: 2
|   |   |--- LeadTime >  16.50
|   |   |   |--- class: 6
```
