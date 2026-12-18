# Clustering Leaderboard (Ranked by Silhouette + Davies–Bouldin)

> **Ranking formula:** `combined_score = 0.5 × Silhouette + 0.5 × (1 / (1 + Davies–Bouldin))` (higher is better — rewards both high Silhouette and low Davies–Bouldin equally).
> **Note on feature spaces:** `2D PCA` models are scored in the 2D PCA projection (`67.57%` explained variance); `silhouette_4d_ref` reports their silhouette evaluated back in the full 4D reference space (`0.3253–0.3474`) for direct comparison with `4D Trial A` models.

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
