# Clustering Leaderboard (Validation Silhouette Score)

| rank | model_name | stage | model_family | primary_value | davies_bouldin | calinski_harabasz | n_clusters | delta_vs_best_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | GMM (Optuna 4D) | optimized | gmm | 0.4190 | 0.8999 | 4843.0300 | 8 | 0.0065 |
| 2 | K-Means (Optuna 4D) | optimized | kmeans | 0.4175 | 1.0543 | 5059.4000 | 6 | 0.0050 |
| 3 | GMM (Tuned PCA90) | optimized | gmm | 0.4165 | 0.9566 | 4946.8500 | 8 | 0.0040 |
| 4 | E-Means (Baseline) | baseline | emeans | 0.4125 | 1.0551 | 5059.7100 | 6 | 0.0000 |
| 5 | Agglomerative (Optuna 4D) | optimized | agglomerative | 0.4112 | 1.0502 | 4894.1200 | 6 | -0.0013 |
| 6 | E-Means (Optuna) | optimized | emeans | 0.4022 | 1.0496 | 4658.5200 | 7 | -0.0103 |
| 7 | GMM (Baseline 4D) | baseline | gmm | 0.3850 | 1.1732 | 4642.0200 | 4 | -0.0275 |
| 8 | Agglomerative (Baseline 4D) | baseline | agglomerative | 0.3838 | 1.1730 | 4657.9100 | 4 | -0.0287 |
| 9 | K-Means (Baseline 4D) | baseline | kmeans | 0.3627 | 1.1456 | 4958.5900 | 4 | -0.0498 |
| 10 | HDBSCAN (Optuna 4D) | optimized | hdbscan | 0.3549 | 1.0389 | 4402.7000 | 6 | -0.0576 |
| 11 | HDBSCAN (Baseline 4D) | baseline | hdbscan | 0.2639 | 1.3357 | 3654.0400 | 14 | -0.1486 |
