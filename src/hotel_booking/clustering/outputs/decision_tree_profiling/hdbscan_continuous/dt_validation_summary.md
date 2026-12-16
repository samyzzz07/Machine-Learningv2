# HDBSCAN (Continuous FAMD) — Decision Tree Surrogate Validation Report

## Overview
- **Model Key:** `hdbscan_continuous` | **Feature Space:** `Continuous_FAMD` | **Tree Feature Mode:** `model`
- **Clusters Evaluated:** `3` (Train n = `37,135`, Val n = `10,610`)
- **Selected Surrogate Depth:** `max_depth=3` (actual depth `3`, `8` leaves)
- **Validation Surrogate Fidelity:** Accuracy = **`96.51%`**, Macro-F1 = **`96.03%`**, Balanced Acc = **`95.11%`**
- **Partition Agreement (Tree vs. Clustering on Val):** ARI = **`0.9001`**, AMI = **`0.8443`**
- **Generalization Check (Train − Val Fidelity Gap):** `-0.01% pts` | **Weighted Val Leaf Purity:** `96.51%`
- **Leakage Control:** Surrogate tree fitted strictly on the 70% training split using unscaled pre-arrival features; `ADR` and `IsCanceled` were excluded from tree inputs and attached strictly post-hoc per leaf.

## 1. Depth Sweep (Interpretability vs. Fidelity)

| max_depth | actual_depth | n_leaves | train_accuracy | val_accuracy | fidelity_gap | val_macro_f1 | val_weighted_f1 | val_balanced_accuracy | val_ari | val_ami | val_leaf_purity_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 0.9601 | 0.9604 | -0.0003 | 0.9563 | 0.9606 | 0.9609 | 0.8857 | 0.8264 | 96.04 |
| 3 | 3 | 8 | 0.9651 | 0.9651 | -0.0001 | 0.9603 | 0.9649 | 0.9511 | 0.9001 | 0.8443 | 96.51 |
| 4 | 4 | 14 | 0.9701 | 0.9696 | 0.0005 | 0.966 | 0.9695 | 0.9652 | 0.9119 | 0.8561 | 96.96 |
| 5 | 5 | 21 | 0.9716 | 0.9708 | 0.0008 | 0.967 | 0.9706 | 0.9602 | 0.9155 | 0.8587 | 97.08 |
| 6 | 6 | 24 | 0.9734 | 0.9727 | 0.0008 | 0.9691 | 0.9725 | 0.9648 | 0.9214 | 0.8652 | 97.27 |

## 2. Per-Cluster Recoverability (Validation Set, depth=3)

| cluster | label | val_support | val_share_pct | precision | recall | f1 | top_predicted_as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | C0 | 5730 | 54.01 | 0.9544 | 0.9967 | 0.9751 | C0 |
| 1 | C1 | 2380 | 22.43 | 0.9609 | 0.9399 | 0.9503 | C1 |
| 2 | C2 | 2500 | 23.56 | 0.9974 | 0.9168 | 0.9554 | C2 |

## 3. Feature Importances (Top 10, depth=3)

| feature | gini_importance | val_perm_importance_acc | val_perm_std_acc | val_perm_importance_macro_f1 |
| --- | --- | --- | --- | --- |
| WeekendRatio | 0.589 | 0.3903 | 0.0087 | 0.4206 |
| RequestsPerNight | 0.3982 | 0.2269 | 0.0055 | 0.3281 |
| TotalNights | 0.0059 | 0.0357 | 0.0015 | 0.041 |
| CustomerType=Transient-Party | 0.0042 | 0 | 0 | 0 |
| MarketSegment=Groups | 0.0026 | 0 | 0 | 0 |
| LeadTime | 0 | 0 | 0 | 0 |
| MarketSegment=Aviation | 0 | 0 | 0 | 0 |
| MarketSegment=Complementary | 0 | 0 | 0 | 0 |
| MarketSegment=Corporate | 0 | 0 | 0 | 0 |
| MarketSegment=Direct | 0 | 0 | 0 | 0 |

## 4. Leaf Rules & Post-Hoc Business Outcomes (depth=3)

| leaf_id | predicted_label | val_n | val_share_pct | val_purity_pct | ADR_mean_posthoc | CancelRate_pct_posthoc | rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | C0 | 5342 | 50.35 | 98.9 | 112.57 | 32.61 | WeekendRatio > 0.08 AND RequestsPerNight <= 0.90 AND NOT (MarketSegment=Groups) |
| 13 | C0 | 307 | 2.89 | 56.68 | 119.01 | 17.26 | WeekendRatio > 0.08 AND RequestsPerNight > 0.90 AND RequestsPerNight <= 1.42 |
| 11 | C0 | 275 | 2.59 | 80.36 | 88.46 | 30.91 | WeekendRatio > 0.08 AND RequestsPerNight <= 0.90 AND MarketSegment=Groups |
| 4 | C0 | 60 | 0.57 | 55 | 101.1 | 18.33 | WeekendRatio <= 0.08 AND RequestsPerNight <= 0.23 AND TotalNights > 4.50 |
| 6 | C1 | 2028 | 19.11 | 98.52 | 115.9 | 21.5 | WeekendRatio <= 0.08 AND RequestsPerNight > 0.23 AND NOT (CustomerType=Transient-Party) |
| 7 | C1 | 207 | 1.95 | 76.81 | 104.62 | 11.11 | WeekendRatio <= 0.08 AND RequestsPerNight > 0.23 AND CustomerType=Transient-Party |
| 14 | C1 | 93 | 0.88 | 86.02 | 129.38 | 13.98 | WeekendRatio > 0.08 AND RequestsPerNight > 0.90 AND RequestsPerNight > 1.42 |
| 3 | C2 | 2298 | 21.66 | 99.74 | 107.1 | 36.55 | WeekendRatio <= 0.08 AND RequestsPerNight <= 0.23 AND TotalNights <= 4.50 |

## 5. Raw Decision Tree Rules (`export_text`)

```text
|--- WeekendRatio <= 0.08
|   |--- RequestsPerNight <= 0.23
|   |   |--- TotalNights <= 4.50
|   |   |   |--- class: 2
|   |   |--- TotalNights >  4.50
|   |   |   |--- class: 0
|   |--- RequestsPerNight >  0.23
|   |   |--- CustomerType=Transient-Party <= 0.50
|   |   |   |--- class: 1
|   |   |--- CustomerType=Transient-Party >  0.50
|   |   |   |--- class: 1
|--- WeekendRatio >  0.08
|   |--- RequestsPerNight <= 0.90
|   |   |--- MarketSegment=Groups <= 0.50
|   |   |   |--- class: 0
|   |   |--- MarketSegment=Groups >  0.50
|   |   |   |--- class: 0
|   |--- RequestsPerNight >  0.90
|   |   |--- RequestsPerNight <= 1.42
|   |   |   |--- class: 0
|   |   |--- RequestsPerNight >  1.42
|   |   |   |--- class: 1
```
