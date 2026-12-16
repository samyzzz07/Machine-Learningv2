# Cross-Model Decision Tree Surrogate Validation Summary

- **Tree Feature Mode:** `model` (unscaled pre-arrival features only; `ADR` and `IsCanceled` strictly excluded from tree inputs).
- **Validation Protocol:** Surrogate `DecisionTreeClassifier` fitted strictly on the 70% training split and evaluated on the 20% validation split (10% holdout untouched).
- **Most Rule-Interpretable Clustering:** **HDBSCAN (Continuous FAMD)** — Validation Fidelity **`96.51%`**, Macro-F1 **`96.03%`**, ARI **`0.9001`** at `max_depth=3` (`8` leaves).

## Cross-Model Comparison Table (Ranked by Validation Surrogate Fidelity)

| display_name | feature_space | n_clusters | report_depth | n_leaves | depth3_val_accuracy | depth4_val_accuracy | val_accuracy | val_macro_f1 | val_ari | fidelity_gap | top_feature_1 | top_feature_2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HDBSCAN (Continuous FAMD) | Continuous_FAMD | 3 | 3 | 8 | 0.9651 | 0.9696 | 0.9651 | 0.9603 | 0.9001 | -0.0001 | WeekendRatio | RequestsPerNight |
| GMM (Optuna 4D) | 4D_Trial_A | 8 | 3 | 8 | 0.955 | 0.9582 | 0.955 | 0.9371 | 0.92 | 0.0036 | HasSpecialReq | HasWeekend |
| HDBSCAN (Optuna 4D) | 4D_Trial_A | 6 | 3 | 8 | 0.9337 | 0.9645 | 0.9337 | 0.9138 | 0.8909 | 0.0061 | HasSpecialReq | HasWeekend |
| K-Means (Optuna 4D) | 4D_Trial_A | 6 | 3 | 8 | 0.9336 | 0.9491 | 0.9336 | 0.9142 | 0.8752 | 0.0045 | HasWeekend | HasSpecialReq |
| HDBSCAN (2D PCA) | 2D_PCA | 4 | 3 | 8 | 0.9266 | 0.9637 | 0.9266 | 0.9264 | 0.8191 | 0.0016 | HasSpecialReq | HasWeekend |
| Agglomerative (Optuna 4D) | 4D_Trial_A | 6 | 3 | 8 | 0.9221 | 0.961 | 0.9221 | 0.8996 | 0.8567 | 0.0057 | HasWeekend | HasSpecialReq |
| E-Means (Optuna 4D) | 4D_Trial_A | 7 | 3 | 8 | 0.914 | 0.955 | 0.914 | 0.86 | 0.8682 | 0.0038 | HasWeekend | HasSpecialReq |
| K-Means (2D PCA) | 2D_PCA | 5 | 3 | 8 | 0.888 | 0.9369 | 0.888 | 0.8726 | 0.7695 | -0.0006 | HasSpecialReq | TotalNights |
| Agglomerative (2D PCA) | 2D_PCA | 5 | 3 | 8 | 0.8874 | 0.9232 | 0.8874 | 0.8732 | 0.7673 | -0.0011 | HasSpecialReq | TotalNights |
| GMM (2D PCA) | 2D_PCA | 5 | 3 | 8 | 0.8843 | 0.9353 | 0.8843 | 0.8663 | 0.7634 | 0.003 | HasSpecialReq | HasWeekend |
| E-Means (2D PCA) | 2D_PCA | 5 | 3 | 8 | 0.8841 | 0.9338 | 0.8841 | 0.8656 | 0.7652 | 0.0036 | HasSpecialReq | HasWeekend |

## How to Read These Metrics
- **`val_accuracy` (Surrogate Fidelity):** Share of unseen validation bookings where a simple shallow decision tree reproduces the clustering model's exact cluster label.
- **`depth3_val_accuracy` / `depth4_val_accuracy`:** Fixed-depth apples-to-apples fidelity comparison across all models regardless of `k`.
- **`val_macro_f1`:** Equal-weight recoverability across all clusters (catches cases where small clusters have blurry rules).
- **`val_ari`:** Chance-adjusted partition agreement between the clustering model and its surrogate tree on validation data.
- **`fidelity_gap` (`train_accuracy - val_accuracy`):** Small gaps (near `0.00`) confirm the extracted business rules generalize stably out of sample.
