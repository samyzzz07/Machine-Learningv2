# Clustering & Customer Segmentation Report

Consolidates Optuna hyperparameter optimization, 2D PCA projection models, continuous FAMD experiments, cluster profiling, decision-tree interpretability, and stability analysis across all 5 clustering families (`GMM`, `K-Means`, `E-Means`, `Agglomerative`, `HDBSCAN`).

## 1. Model Comparison (Validation Set · `n = 10,610`)

> Ranked jointly by **Silhouette** (↑) and **Davies–Bouldin** (↓) via `combined_score = 0.5 × Silhouette + 0.5 × 1 / (1 + Davies–Bouldin)`. `2D PCA` scores are computed in the 2-component PCA space (`67.57%` variance); compare `silhouette_4d_ref` for apples-to-apples scoring against `4D Trial A` models.

| rank | model_name | stage | model_family | feature_space | combined_score | primary_value | davies_bouldin | silhouette_4d_ref | calinski_harabasz | n_clusters | delta_vs_best_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | GMM (2D PCA) | optimized | gmm | 2D PCA | 0.5898 | 0.5455 | 0.5768 | 0.3363 | 15542.3900 | 5 | 0.1403 |
| 2 | K-Means (2D PCA) | optimized | kmeans | 2D PCA | 0.5898 | 0.5457 | 0.5775 | 0.3349 | 15643.2700 | 5 | 0.1403 |
| 3 | E-Means (2D PCA) | optimized | emeans | 2D PCA | 0.5898 | 0.5457 | 0.5775 | 0.3349 | 15643.2700 | 5 | 0.1403 |
| 4 | Agglomerative (2D PCA) | optimized | agglomerative | 2D PCA | 0.5873 | 0.5413 | 0.5792 | 0.3253 | 15524.6600 | 5 | 0.1377 |
| 5 | HDBSCAN (2D PCA) | optimized | hdbscan | 2D PCA | 0.5770 | 0.5466 | 0.6461 | 0.3474 | 14423.0600 | 4 | 0.1275 |
| 6 | GMM (Optuna 4D) | optimized | gmm | 4D Trial A | 0.4727 | 0.4190 | 0.8999 | 0.4190 | 4843.0300 | 8 | 0.0231 |
| 7 | GMM (Tuned PCA90) | optimized | gmm | PCA90 | 0.4638 | 0.4165 | 0.9566 | — | 4946.8500 | 8 | 0.0142 |
| 8 | K-Means (Optuna 4D) | optimized | kmeans | 4D Trial A | 0.4521 | 0.4175 | 1.0543 | 0.4175 | 5059.4000 | 6 | 0.0026 |
| 9 | E-Means (Baseline) | baseline | emeans | 4D Trial A | 0.4495 | 0.4125 | 1.0551 | 0.4125 | 5059.7100 | 6 | 0.0000 |
| 10 | Agglomerative (Optuna 4D) | optimized | agglomerative | 4D Trial A | 0.4495 | 0.4112 | 1.0502 | 0.4112 | 4894.1200 | 6 | -0.0001 |
| 11 | E-Means (Optuna) | optimized | emeans | 4D Trial A | 0.4451 | 0.4022 | 1.0496 | 0.4022 | 4658.5200 | 7 | -0.0045 |
| 12 | HDBSCAN (Optuna 4D) | optimized | hdbscan | 4D Trial A | 0.4227 | 0.3549 | 1.0389 | 0.3549 | 4402.7000 | 6 | -0.0269 |
| 13 | GMM (Baseline 4D) | baseline | gmm | 4D Trial A | 0.4226 | 0.3850 | 1.1732 | 0.3850 | 4642.0200 | 4 | -0.0270 |
| 14 | Agglomerative (Baseline 4D) | baseline | agglomerative | 4D Trial A | 0.4220 | 0.3838 | 1.1730 | 0.3838 | 4657.9100 | 4 | -0.0276 |
| 15 | K-Means (Baseline 4D) | baseline | kmeans | 4D Trial A | 0.4144 | 0.3627 | 1.1456 | 0.3627 | 4958.5900 | 4 | -0.0352 |
| 16 | HDBSCAN (Continuous FAMD) | optimized | hdbscan | Continuous FAMD | 0.4003 | 0.3283 | 1.1171 | — | 4421.0500 | 3 | -0.0492 |
| 17 | HDBSCAN (Baseline 4D) | baseline | hdbscan | 4D Trial A | 0.3460 | 0.2639 | 1.3357 | 0.2639 | 3654.0400 | 14 | -0.1035 |

## 2. Collected Local Model Artifacts (`outputs/models/clustering/`)

All 15 trained clustering `.pkl` files have been consolidated into `outputs/models/clustering/`. Thirteen models expose direct `.predict()` inference in **Live Inference** (including all 5 `2D PCA` models and soft cluster membership probabilities for all 4 GMM variants).

## 3. Surrogate Decision-Tree Interpretability Summary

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
