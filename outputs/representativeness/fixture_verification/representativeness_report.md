# Tight vs. Merged/Dispersed Cluster Representativeness Fixture

## 1. Evaluation Views & Leakage Control

- **`within_feature_space`** (*Within-feature-space view*): 4D synthetic clustering space (Euclidean distance).
- **`independent_external_signal`** (*Independent evaluation view*): Independent 2D external measurement excluded from clustering and medoid selection (Euclidean distance).

> Verification fixture: C0, C1, C2 are tight clusters; C3 deliberately merges two distant sub-groups. The independent 2D signal is never used for clustering or medoid selection.

## 3. Held-Out Representativeness Summary (Validation Split)

| config_name | model_name | view_name | is_independent_view | n_representatives | train_assigned_fraction | eval_assigned_fraction | assigned_sample_weighted_median | assigned_sample_weighted_p90 | assigned_cluster_avg_median | nearest_rep_sample_weighted_mean | baseline_random_per_cluster_nearest_mean | baseline_global_random_nearest_mean | gain_nearest_vs_global_random_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixture_merged_k4 | Merged-Partition | within_feature_space | No | 4 | 1.0000 | 1.0000 | 0.3672 | 8.1877 | 1.2959 | 1.4435 | 1.6659 | 2.8892 | 50.0368 |
| fixture_merged_k4 | Merged-Partition | independent_external_signal | Yes | 4 | 1.0000 | 1.0000 | 0.4019 | 10.0068 | 1.5363 | 1.3005 | 1.5918 | 2.7293 | 52.3487 |
| fixture_kmeans_k4 | K-Means | within_feature_space | No | 4 | 1.0000 | 1.0000 | 0.3736 | 5.7266 | 0.9758 | 1.3973 | 1.4864 | 2.8892 | 51.6372 |
| fixture_kmeans_k4 | K-Means | independent_external_signal | Yes | 4 | 1.0000 | 1.0000 | 0.3847 | 4.8030 | 0.9065 | 1.2438 | 1.2721 | 2.7293 | 54.4277 |
| fixture_kmeans_k5 | K-Means | within_feature_space | No | 5 | 1.0000 | 1.0000 | 0.2864 | 0.4358 | 0.2923 | 0.2980 | 0.3921 | 2.4105 | 87.6387 |
| fixture_kmeans_k5 | K-Means | independent_external_signal | Yes | 5 | 1.0000 | 1.0000 | 0.3269 | 0.5496 | 0.3323 | 0.3447 | 0.3185 | 2.2975 | 84.9984 |

## 4. Matched Representative-Count (`k`) Comparisons

| view_name | n_representatives | rank_nearest_rep_at_k | config_name | model_name | nearest_rep_sample_weighted_mean | assigned_sample_weighted_mean | assigned_cluster_avg_mean | baseline_global_random_nearest_mean | gain_nearest_vs_global_random_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent_external_signal | 4 | 1 | fixture_kmeans_k4 | K-Means | 1.2438 | 1.2335 | 0.8872 | 2.7293 | 54.4277 |
| independent_external_signal | 4 | 2 | fixture_merged_k4 | Merged-Partition | 1.3005 | 2.2755 | 1.5536 | 2.7293 | 52.3487 |
| within_feature_space | 4 | 1 | fixture_kmeans_k4 | K-Means | 1.3973 | 1.4089 | 0.9897 | 2.8892 | 51.6372 |
| within_feature_space | 4 | 2 | fixture_merged_k4 | Merged-Partition | 1.4435 | 1.9114 | 1.3059 | 2.8892 | 50.0368 |

## 5. Per-Cluster Diagnostics (Where Representation Succeeds or Fails)

| config_name | view_name | cluster_id | representative_id | train_size | eval_size | status | median_distance | p90_distance | mean_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixture_kmeans_k5 | independent_external_signal | 4 | tr_134 | 60 | 30 | ok | 0.4544 | 0.6317 | 0.4507 |
| fixture_kmeans_k5 | independent_external_signal | 3 | tr_225 | 60 | 30 | ok | 0.3438 | 0.5405 | 0.3654 |
| fixture_kmeans_k5 | independent_external_signal | 1 | tr_283 | 60 | 30 | ok | 0.2860 | 0.5308 | 0.3068 |
| fixture_kmeans_k5 | independent_external_signal | 2 | tr_019 | 60 | 30 | ok | 0.3332 | 0.5008 | 0.3430 |
| fixture_kmeans_k5 | independent_external_signal | 0 | tr_080 | 60 | 30 | ok | 0.2442 | 0.4498 | 0.2573 |
| fixture_kmeans_k5 | within_feature_space | 2 | tr_019 | 60 | 30 | ok | 0.3126 | 0.5079 | 0.3155 |
| fixture_kmeans_k5 | within_feature_space | 1 | tr_283 | 60 | 30 | ok | 0.3104 | 0.4404 | 0.3056 |
| fixture_kmeans_k5 | within_feature_space | 0 | tr_080 | 60 | 30 | ok | 0.2640 | 0.4251 | 0.2728 |
| fixture_kmeans_k5 | within_feature_space | 3 | tr_225 | 60 | 30 | ok | 0.2869 | 0.4195 | 0.2944 |
| fixture_kmeans_k5 | within_feature_space | 4 | tr_134 | 60 | 30 | ok | 0.2876 | 0.4052 | 0.3015 |
| fixture_merged_k4 | independent_external_signal | 3 | tr_288 | 120 | 60 | ok | 5.1135 | 10.1152 | 5.1633 |
| fixture_merged_k4 | independent_external_signal | 2 | tr_134 | 60 | 30 | ok | 0.4544 | 0.6317 | 0.4507 |
| fixture_merged_k4 | independent_external_signal | 0 | tr_019 | 60 | 30 | ok | 0.3332 | 0.5008 | 0.3430 |
| fixture_merged_k4 | independent_external_signal | 1 | tr_080 | 60 | 30 | ok | 0.2442 | 0.4498 | 0.2573 |
| fixture_merged_k4 | within_feature_space | 3 | tr_288 | 120 | 60 | ok | 4.3193 | 8.3012 | 4.3337 |
| fixture_merged_k4 | within_feature_space | 0 | tr_019 | 60 | 30 | ok | 0.3126 | 0.5079 | 0.3155 |
| fixture_merged_k4 | within_feature_space | 1 | tr_080 | 60 | 30 | ok | 0.2640 | 0.4251 | 0.2728 |
| fixture_merged_k4 | within_feature_space | 2 | tr_134 | 60 | 30 | ok | 0.2876 | 0.4052 | 0.3015 |

