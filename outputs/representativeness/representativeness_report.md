# Cluster Representativeness Evaluation Report (City Hotel H2)

## 1. Evaluation Views & Leakage Control

- **`within_feature_space`** (*Within-feature-space view*): Within-feature-space representativeness over clustering features ['LeadTime', 'TotalNights', 'HasWeekend', 'HasSpecialReq'].
- **`independent_posthoc_outcomes`** (*Independent evaluation view*): Independent post-hoc booking outcomes excluded from clustering and tuning (ADR, IsCanceled; train-standardized Euclidean).
- **`independent_excluded_attributes`** (*Independent evaluation view*): Independent pre-arrival booking/customer attributes excluded from clustering (TotalGuests, IsRepeatedGuest, HasPreviousCancellation, HasPreviousBookings, RequiredCarParkingSpaces, MarketSegment, Meal, DepositType, CustomerType, ReservedRoomType; train-fitted Euclidean).

> Leakage control: preprocessing, clustering, and medoid selection fit strictly on the 70% training split. Per-model selection for locked 10% holdout verification uses `within_feature_space` only; independent evaluation views are strictly excluded from clustering, medoid selection, and model selection.

## 2. Assignment Rule & Nearest-Medoid Dependence Disclosure

The following configurations assign held-out samples using **nearest training medoids** (`uses_nearest_medoid_assignment=True`): `spearman_theta60, spearman_theta70, spearman_theta80, spearman_theta90`. Within-feature-space distances for those configurations favor the training medoids by construction; use the independent view(s) and the common nearest-representative baseline comparison to judge them fairly.

## 3. Held-Out Representativeness Summary (Validation Split)

| config_name | model_name | view_name | is_independent_view | n_representatives | train_assigned_fraction | eval_assigned_fraction | assigned_sample_weighted_median | assigned_sample_weighted_p90 | assigned_cluster_avg_median | nearest_rep_sample_weighted_mean | baseline_random_per_cluster_nearest_mean | baseline_global_random_nearest_mean | gain_nearest_vs_global_random_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kmeans_k3 | K-Means | within_feature_space | No | 3 | 1.0000 | 1.0000 | 1.2394 | 2.5095 | 1.3137 | 1.4030 | 1.6982 | 1.8607 | 24.5957 |
| kmeans_k3 | K-Means | independent_posthoc_outcomes | Yes | 3 | 1.0000 | 1.0000 | 1.4746 | 2.6081 | 1.5313 | 1.4851 | 1.5586 | 1.5858 | 6.3492 |
| kmeans_k3 | K-Means | independent_excluded_attributes | Yes | 3 | 1.0000 | 1.0000 | 2.0189 | 3.5078 | 2.1561 | 2.5160 | 2.6153 | 2.6387 | 4.6499 |
| kmeans_k4 | K-Means | within_feature_space | No | 4 | 1.0000 | 1.0000 | 1.1433 | 2.2487 | 1.3337 | 1.2272 | 1.5283 | 1.7097 | 28.2174 |
| kmeans_k4 | K-Means | independent_posthoc_outcomes | Yes | 4 | 1.0000 | 1.0000 | 2.1912 | 2.6466 | 1.9717 | 1.8710 | 1.5587 | 1.6312 | -14.7012 |
| kmeans_k4 | K-Means | independent_excluded_attributes | Yes | 4 | 1.0000 | 1.0000 | 2.0000 | 3.2101 | 1.9765 | 2.2573 | 2.8178 | 2.5359 | 10.9860 |
| kmeans_k5 | K-Means | within_feature_space | No | 5 | 1.0000 | 1.0000 | 0.9650 | 2.0509 | 1.1408 | 1.0488 | 1.4005 | 1.5634 | 32.9150 |
| kmeans_k5 | K-Means | independent_posthoc_outcomes | Yes | 5 | 1.0000 | 1.0000 | 2.2170 | 3.1303 | 2.2830 | 1.9686 | 1.6422 | 1.7861 | -10.2157 |
| kmeans_k5 | K-Means | independent_excluded_attributes | Yes | 5 | 1.0000 | 1.0000 | 2.0000 | 3.5078 | 2.1829 | 2.3471 | 2.6794 | 2.7648 | 15.1071 |
| kmeans_k6 | K-Means | within_feature_space | No | 6 | 1.0000 | 1.0000 | 0.9472 | 2.0004 | 1.0597 | 0.9893 | 1.2209 | 1.4605 | 32.2603 |
| kmeans_k6 | K-Means | independent_posthoc_outcomes | Yes | 6 | 1.0000 | 1.0000 | 2.1956 | 3.0676 | 1.9350 | 1.8612 | 1.5884 | 1.5655 | -18.8871 |
| kmeans_k6 | K-Means | independent_excluded_attributes | Yes | 6 | 1.0000 | 1.0000 | 2.0189 | 5.5031 | 2.7040 | 2.5985 | 2.7912 | 2.9199 | 11.0094 |
| kmeans_k8 | K-Means | within_feature_space | No | 8 | 1.0000 | 1.0000 | 0.7927 | 1.6319 | 0.8242 | 0.8554 | 1.0706 | 1.2563 | 31.9089 |
| kmeans_k8 | K-Means | independent_posthoc_outcomes | Yes | 8 | 1.0000 | 1.0000 | 2.1899 | 3.0593 | 1.9312 | 1.8279 | 1.6176 | 1.6005 | -14.2093 |
| kmeans_k8 | K-Means | independent_excluded_attributes | Yes | 8 | 1.0000 | 1.0000 | 2.0189 | 4.5481 | 2.2710 | 2.5682 | 2.7181 | 2.8652 | 10.3669 |
| gmm_full_k3 | GMM | within_feature_space | No | 3 | 1.0000 | 1.0000 | 1.2394 | 2.5095 | 1.3101 | 1.4030 | 1.7058 | 1.8607 | 24.5957 |
| gmm_full_k3 | GMM | independent_posthoc_outcomes | Yes | 3 | 1.0000 | 1.0000 | 1.4746 | 2.6081 | 1.5332 | 1.4851 | 1.6656 | 1.5858 | 6.3492 |
| gmm_full_k3 | GMM | independent_excluded_attributes | Yes | 3 | 1.0000 | 1.0000 | 2.0189 | 3.5078 | 2.1561 | 2.5160 | 2.5845 | 2.6387 | 4.6499 |
| gmm_full_k4 | GMM | within_feature_space | No | 4 | 1.0000 | 1.0000 | 1.0701 | 2.1683 | 1.0563 | 1.1589 | 1.5250 | 1.7097 | 32.2167 |
| gmm_full_k4 | GMM | independent_posthoc_outcomes | Yes | 4 | 1.0000 | 1.0000 | 1.8606 | 2.7348 | 1.7316 | 1.6349 | 1.6579 | 1.6312 | -0.2277 |
| gmm_full_k4 | GMM | independent_excluded_attributes | Yes | 4 | 1.0000 | 1.0000 | 2.4495 | 3.7821 | 2.4438 | 2.7621 | 2.4179 | 2.5359 | -8.9234 |
| gmm_full_k5 | GMM | within_feature_space | No | 5 | 1.0000 | 1.0000 | 1.0233 | 2.1339 | 0.8276 | 1.0585 | 1.3533 | 1.5634 | 32.2931 |
| gmm_full_k5 | GMM | independent_posthoc_outcomes | Yes | 5 | 1.0000 | 1.0000 | 1.6295 | 2.8111 | 1.8857 | 1.7169 | 1.7611 | 1.7861 | 3.8770 |
| gmm_full_k5 | GMM | independent_excluded_attributes | Yes | 5 | 1.0000 | 1.0000 | 2.4495 | 3.7821 | 2.3557 | 2.7137 | 2.7907 | 2.7648 | 1.8487 |
| gmm_full_k6 | GMM | within_feature_space | No | 6 | 1.0000 | 1.0000 | 0.9625 | 2.0373 | 0.9484 | 1.0230 | 1.3028 | 1.4605 | 29.9539 |
| gmm_full_k6 | GMM | independent_posthoc_outcomes | Yes | 6 | 1.0000 | 1.0000 | 1.4294 | 2.6444 | 1.4007 | 1.5069 | 1.6494 | 1.5655 | 3.7476 |
| gmm_full_k6 | GMM | independent_excluded_attributes | Yes | 6 | 1.0000 | 1.0000 | 2.4495 | 3.7821 | 2.2933 | 2.6377 | 2.6392 | 2.9199 | 9.6647 |
| gmm_full_k8 | GMM | within_feature_space | No | 8 | 1.0000 | 1.0000 | 0.8528 | 1.6854 | 0.8200 | 0.9206 | 1.1953 | 1.2563 | 26.7227 |
| gmm_full_k8 | GMM | independent_posthoc_outcomes | Yes | 8 | 1.0000 | 1.0000 | 1.5485 | 2.6122 | 1.5096 | 1.4938 | 1.6934 | 1.6005 | 6.6662 |
| gmm_full_k8 | GMM | independent_excluded_attributes | Yes | 8 | 1.0000 | 1.0000 | 2.0000 | 3.5078 | 1.9958 | 2.4036 | 3.0528 | 2.8652 | 16.1094 |
| emeans_k3 | E-Means | within_feature_space | No | 3 | 1.0000 | 1.0000 | 1.3936 | 2.4105 | 1.4641 | 1.4347 | 1.6752 | 1.8607 | 22.8950 |
| emeans_k3 | E-Means | independent_posthoc_outcomes | Yes | 3 | 1.0000 | 1.0000 | 2.1679 | 3.1768 | 1.9807 | 1.9724 | 1.6776 | 1.5858 | -24.3821 |
| emeans_k3 | E-Means | independent_excluded_attributes | Yes | 3 | 1.0000 | 1.0000 | 2.4495 | 3.7821 | 2.4547 | 2.7659 | 3.2965 | 2.6387 | -4.8198 |
| emeans_k4 | E-Means | within_feature_space | No | 4 | 1.0000 | 1.0000 | 1.0746 | 2.1732 | 1.0549 | 1.1591 | 1.4916 | 1.7097 | 32.2060 |
| emeans_k4 | E-Means | independent_posthoc_outcomes | Yes | 4 | 1.0000 | 1.0000 | 1.7331 | 2.6170 | 1.6437 | 1.5686 | 1.6219 | 1.6312 | 3.8371 |
| emeans_k4 | E-Means | independent_excluded_attributes | Yes | 4 | 1.0000 | 1.0000 | 2.0189 | 3.5078 | 2.0850 | 2.4370 | 2.7063 | 2.5359 | 3.8984 |
| emeans_k5 | E-Means | within_feature_space | No | 5 | 1.0000 | 1.0000 | 1.0568 | 2.2163 | 1.3131 | 1.1738 | 1.3729 | 1.5634 | 24.9164 |
| emeans_k5 | E-Means | independent_posthoc_outcomes | Yes | 5 | 1.0000 | 1.0000 | 2.1895 | 2.6602 | 1.6619 | 1.7559 | 1.5809 | 1.7861 | 1.6946 |
| emeans_k5 | E-Means | independent_excluded_attributes | Yes | 5 | 1.0000 | 1.0000 | 2.4650 | 5.5031 | 2.9620 | 2.7974 | 2.9314 | 2.7648 | -1.1793 |
| emeans_k6 | E-Means | within_feature_space | No | 6 | 1.0000 | 1.0000 | 0.9472 | 2.0037 | 1.0600 | 0.9893 | 1.2773 | 1.4605 | 32.2603 |
| emeans_k6 | E-Means | independent_posthoc_outcomes | Yes | 6 | 1.0000 | 1.0000 | 2.1955 | 3.0649 | 1.9350 | 1.8612 | 1.5287 | 1.5655 | -18.8871 |
| emeans_k6 | E-Means | independent_excluded_attributes | Yes | 6 | 1.0000 | 1.0000 | 2.0189 | 5.5031 | 2.7040 | 2.5985 | 2.7625 | 2.9199 | 11.0094 |
| emeans_k8 | E-Means | within_feature_space | No | 8 | 1.0000 | 1.0000 | 0.8005 | 1.5195 | 0.8360 | 0.8585 | 1.0721 | 1.2563 | 31.6639 |
| emeans_k8 | E-Means | independent_posthoc_outcomes | Yes | 8 | 1.0000 | 1.0000 | 2.1814 | 3.0891 | 1.8905 | 1.8099 | 1.6956 | 1.6005 | -13.0822 |
| emeans_k8 | E-Means | independent_excluded_attributes | Yes | 8 | 1.0000 | 1.0000 | 2.4495 | 4.7629 | 2.4571 | 2.6988 | 2.7260 | 2.8652 | 5.8076 |
| agglomerative_ward_k3 | Agglomerative (ward) | within_feature_space | No | 3 | 1.0000 | 1.0000 | 1.2636 | 2.5102 | 1.3420 | 1.4039 | 1.7274 | 1.8577 | 24.4295 |
| agglomerative_ward_k3 | Agglomerative (ward) | independent_posthoc_outcomes | Yes | 3 | 1.0000 | 1.0000 | 2.2245 | 2.7992 | 2.1923 | 1.9651 | 1.6854 | 1.7397 | -12.9596 |
| agglomerative_ward_k3 | Agglomerative (ward) | independent_excluded_attributes | Yes | 3 | 1.0000 | 1.0000 | 2.4650 | 3.7821 | 2.3100 | 2.7160 | 2.9815 | 2.8545 | 4.8512 |
| agglomerative_ward_k4 | Agglomerative (ward) | within_feature_space | No | 4 | 1.0000 | 1.0000 | 1.0568 | 2.1797 | 1.0621 | 1.1656 | 1.5188 | 1.5785 | 26.1596 |
| agglomerative_ward_k4 | Agglomerative (ward) | independent_posthoc_outcomes | Yes | 4 | 1.0000 | 1.0000 | 2.1817 | 3.2204 | 2.0363 | 1.9741 | 1.6911 | 1.6653 | -18.5434 |
| agglomerative_ward_k4 | Agglomerative (ward) | independent_excluded_attributes | Yes | 4 | 1.0000 | 1.0000 | 2.4650 | 3.7821 | 2.2965 | 2.7215 | 2.8224 | 2.9457 | 7.6115 |
| agglomerative_ward_k5 | Agglomerative (ward) | within_feature_space | No | 5 | 1.0000 | 1.0000 | 0.9831 | 1.9259 | 1.0238 | 1.0568 | 1.3673 | 1.5678 | 32.5943 |
| agglomerative_ward_k5 | Agglomerative (ward) | independent_posthoc_outcomes | Yes | 5 | 1.0000 | 1.0000 | 1.8475 | 2.7873 | 1.7509 | 1.6936 | 1.7404 | 1.6751 | -1.1019 |
| agglomerative_ward_k5 | Agglomerative (ward) | independent_excluded_attributes | Yes | 5 | 1.0000 | 1.0000 | 2.4650 | 10.7867 | 3.9535 | 3.4114 | 2.8825 | 2.7575 | -23.7126 |
| agglomerative_ward_k6 | Agglomerative (ward) | within_feature_space | No | 6 | 1.0000 | 1.0000 | 0.9270 | 1.8063 | 0.9309 | 0.9888 | 1.2887 | 1.4801 | 33.1924 |
| agglomerative_ward_k6 | Agglomerative (ward) | independent_posthoc_outcomes | Yes | 6 | 1.0000 | 1.0000 | 1.6827 | 2.7873 | 1.5915 | 1.6038 | 1.6168 | 1.6320 | 1.7298 |
| agglomerative_ward_k6 | Agglomerative (ward) | independent_excluded_attributes | Yes | 6 | 1.0000 | 1.0000 | 2.4650 | 7.9059 | 3.6311 | 3.2743 | 2.7710 | 2.8080 | -16.6093 |
| agglomerative_ward_k8 | Agglomerative (ward) | within_feature_space | No | 8 | 1.0000 | 1.0000 | 0.7681 | 1.6379 | 0.8234 | 0.8602 | 1.0515 | 1.2339 | 30.2814 |
| agglomerative_ward_k8 | Agglomerative (ward) | independent_posthoc_outcomes | Yes | 8 | 1.0000 | 1.0000 | 1.2805 | 2.6471 | 1.2846 | 1.4218 | 1.6459 | 1.6167 | 12.0555 |
| agglomerative_ward_k8 | Agglomerative (ward) | independent_excluded_attributes | Yes | 8 | 1.0000 | 1.0000 | 2.0189 | 6.9426 | 3.1671 | 3.0005 | 2.7361 | 2.8767 | -4.3025 |
| hdbscan_mcs4pct | HDBSCAN | within_feature_space | No | 13 | 0.8767 | 0.9541 | 0.6418 | 1.5061 | 0.6777 | 0.7290 | 0.8107 | 0.9817 | 25.7350 |
| hdbscan_mcs4pct | HDBSCAN | independent_posthoc_outcomes | Yes | 13 | 0.8767 | 0.9541 | 2.1935 | 2.8338 | 1.9430 | 1.8214 | 1.6711 | 1.5832 | -15.0484 |
| hdbscan_mcs4pct | HDBSCAN | independent_excluded_attributes | Yes | 13 | 0.8767 | 0.9541 | 2.4650 | 7.0851 | 2.9460 | 3.2362 | 2.7217 | 2.7299 | -18.5462 |
| hdbscan_mcs6pct | HDBSCAN | within_feature_space | No | 10 | 0.8427 | 0.9409 | 0.6928 | 1.5061 | 0.7302 | 0.7684 | 0.8652 | 1.0771 | 28.6607 |
| hdbscan_mcs6pct | HDBSCAN | independent_posthoc_outcomes | Yes | 10 | 0.8427 | 0.9409 | 2.1820 | 2.8349 | 1.8714 | 1.7660 | 1.5624 | 1.6264 | -8.5834 |
| hdbscan_mcs6pct | HDBSCAN | independent_excluded_attributes | Yes | 10 | 0.8427 | 0.9409 | 2.4650 | 7.0905 | 3.1856 | 3.2361 | 2.7200 | 2.5407 | -27.3705 |
| hdbscan_mcs8pct | HDBSCAN | within_feature_space | No | 4 | 1.0000 | 0.9870 | 1.0570 | 2.1339 | 1.0436 | 1.1330 | 1.4802 | 1.6611 | 31.7908 |
| hdbscan_mcs8pct | HDBSCAN | independent_posthoc_outcomes | Yes | 4 | 1.0000 | 0.9870 | 2.1441 | 2.8254 | 1.9055 | 1.7842 | 1.6992 | 1.6025 | -11.3374 |
| hdbscan_mcs8pct | HDBSCAN | independent_excluded_attributes | Yes | 4 | 1.0000 | 0.9870 | 2.4650 | 4.7629 | 2.3515 | 2.8387 | 3.1039 | 2.9626 | 4.1818 |
| hdbscan_mcs12pct | HDBSCAN | within_feature_space | No | 4 | 1.0000 | 0.9870 | 1.0570 | 2.1339 | 1.0436 | 1.1330 | 1.4802 | 1.6611 | 31.7908 |
| hdbscan_mcs12pct | HDBSCAN | independent_posthoc_outcomes | Yes | 4 | 1.0000 | 0.9870 | 2.1441 | 2.8254 | 1.9055 | 1.7842 | 1.6992 | 1.6025 | -11.3374 |
| hdbscan_mcs12pct | HDBSCAN | independent_excluded_attributes | Yes | 4 | 1.0000 | 0.9870 | 2.4650 | 4.7629 | 2.3515 | 2.8387 | 3.1039 | 2.9626 | 4.1818 |
| spearman_theta60 | Spearman-Average | within_feature_space | No | 6 | 1.0000 | 1.0000 | 0.0000 | 0.2222 | 0.0000 | 0.0785 | 0.0991 | 0.2004 | 60.8332 |
| spearman_theta60 | Spearman-Average | independent_posthoc_outcomes | Yes | 6 | 1.0000 | 1.0000 | 2.2035 | 2.8414 | 1.9671 | 1.9709 | 1.5854 | 1.6129 | -22.1961 |
| spearman_theta60 | Spearman-Average | independent_excluded_attributes | Yes | 6 | 1.0000 | 1.0000 | 1.4409 | 3.2101 | 1.6576 | 1.9706 | 2.7632 | 3.5287 | 44.1563 |
| spearman_theta70 | Spearman-Average | within_feature_space | No | 6 | 1.0000 | 1.0000 | 0.0000 | 0.2222 | 0.0000 | 0.0785 | 0.0991 | 0.2004 | 60.8332 |
| spearman_theta70 | Spearman-Average | independent_posthoc_outcomes | Yes | 6 | 1.0000 | 1.0000 | 2.2035 | 2.8414 | 1.9671 | 1.9709 | 1.5854 | 1.6129 | -22.1961 |
| spearman_theta70 | Spearman-Average | independent_excluded_attributes | Yes | 6 | 1.0000 | 1.0000 | 1.4409 | 3.2101 | 1.6576 | 1.9706 | 2.7632 | 3.5287 | 44.1563 |
| spearman_theta80 | Spearman-Average | within_feature_space | No | 9 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0086 | 0.0133 | 0.1311 | 93.4592 |
| spearman_theta80 | Spearman-Average | independent_posthoc_outcomes | Yes | 9 | 1.0000 | 1.0000 | 2.1929 | 2.8339 | 1.8527 | 1.8590 | 1.7348 | 1.6423 | -13.1992 |
| spearman_theta80 | Spearman-Average | independent_excluded_attributes | Yes | 9 | 1.0000 | 1.0000 | 2.0000 | 3.5078 | 1.7733 | 2.1088 | 3.0620 | 2.8629 | 26.3404 |
| spearman_theta90 | Spearman-Average | within_feature_space | No | 13 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0029 | 0.0043 | 0.0434 | 93.2334 |
| spearman_theta90 | Spearman-Average | independent_posthoc_outcomes | Yes | 13 | 1.0000 | 1.0000 | 2.1916 | 2.8323 | 1.5085 | 1.8525 | 1.6431 | 1.6276 | -13.8130 |
| spearman_theta90 | Spearman-Average | independent_excluded_attributes | Yes | 13 | 1.0000 | 1.0000 | 2.0000 | 3.5078 | 1.9645 | 2.1158 | 2.7466 | 3.0642 | 30.9504 |

## 4. Matched Representative-Count (`k`) Comparisons

| view_name | n_representatives | rank_nearest_rep_at_k | config_name | model_name | nearest_rep_sample_weighted_mean | assigned_sample_weighted_mean | assigned_cluster_avg_mean | baseline_global_random_nearest_mean | gain_nearest_vs_global_random_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent_excluded_attributes | 3 | 1 | gmm_full_k3 | GMM | 2.5160 | 2.5045 | 2.5051 | 2.6387 | 4.6499 |
| independent_excluded_attributes | 3 | 1 | kmeans_k3 | K-Means | 2.5160 | 2.5048 | 2.5053 | 2.6387 | 4.6499 |
| independent_excluded_attributes | 3 | 3 | agglomerative_ward_k3 | Agglomerative (ward) | 2.7160 | 2.6590 | 2.6859 | 2.8545 | 4.8512 |
| independent_excluded_attributes | 3 | 4 | emeans_k3 | E-Means | 2.7659 | 2.7602 | 2.7684 | 2.6387 | -4.8198 |
| independent_excluded_attributes | 4 | 1 | kmeans_k4 | K-Means | 2.2573 | 2.2385 | 2.3335 | 2.5359 | 10.9860 |
| independent_excluded_attributes | 4 | 2 | emeans_k4 | E-Means | 2.4370 | 2.4381 | 2.4671 | 2.5359 | 3.8984 |
| independent_excluded_attributes | 4 | 3 | agglomerative_ward_k4 | Agglomerative (ward) | 2.7215 | 2.7343 | 2.7187 | 2.9457 | 7.6115 |
| independent_excluded_attributes | 4 | 4 | gmm_full_k4 | GMM | 2.7621 | 2.7471 | 2.7840 | 2.5359 | -8.9234 |
| independent_excluded_attributes | 4 | 5 | hdbscan_mcs12pct | HDBSCAN | 2.8387 | 2.8632 | 2.8049 | 2.9626 | 4.1818 |
| independent_excluded_attributes | 4 | 5 | hdbscan_mcs8pct | HDBSCAN | 2.8387 | 2.8632 | 2.8049 | 2.9626 | 4.1818 |
| independent_excluded_attributes | 5 | 1 | kmeans_k5 | K-Means | 2.3471 | 2.3659 | 2.4703 | 2.7648 | 15.1071 |
| independent_excluded_attributes | 5 | 2 | gmm_full_k5 | GMM | 2.7137 | 2.7256 | 2.7994 | 2.7648 | 1.8487 |
| independent_excluded_attributes | 5 | 3 | emeans_k5 | E-Means | 2.7974 | 2.8196 | 3.2859 | 2.7648 | -1.1793 |
| independent_excluded_attributes | 5 | 4 | agglomerative_ward_k5 | Agglomerative (ward) | 3.4114 | 3.4464 | 4.1272 | 2.7575 | -23.7126 |
| independent_excluded_attributes | 6 | 1 | spearman_theta60 | Spearman-Average | 1.9706 | 1.9706 | 2.1073 | 3.5287 | 44.1563 |
| independent_excluded_attributes | 6 | 1 | spearman_theta70 | Spearman-Average | 1.9706 | 1.9706 | 2.1073 | 3.5287 | 44.1563 |
| independent_excluded_attributes | 6 | 3 | emeans_k6 | E-Means | 2.5985 | 2.6629 | 2.9947 | 2.9199 | 11.0094 |
| independent_excluded_attributes | 6 | 3 | kmeans_k6 | K-Means | 2.5985 | 2.6595 | 2.9961 | 2.9199 | 11.0094 |
| independent_excluded_attributes | 6 | 5 | gmm_full_k6 | GMM | 2.6377 | 2.6579 | 2.5786 | 2.9199 | 9.6647 |
| independent_excluded_attributes | 6 | 6 | agglomerative_ward_k6 | Agglomerative (ward) | 3.2743 | 3.2644 | 3.8465 | 2.8080 | -16.6093 |
| independent_excluded_attributes | 8 | 1 | gmm_full_k8 | GMM | 2.4036 | 2.4152 | 2.5637 | 2.8652 | 16.1094 |
| independent_excluded_attributes | 8 | 2 | kmeans_k8 | K-Means | 2.5682 | 2.5637 | 2.7473 | 2.8652 | 10.3669 |
| independent_excluded_attributes | 8 | 3 | emeans_k8 | E-Means | 2.6988 | 2.7093 | 2.9298 | 2.8652 | 5.8076 |
| independent_excluded_attributes | 8 | 4 | agglomerative_ward_k8 | Agglomerative (ward) | 3.0005 | 2.9924 | 3.4375 | 2.8767 | -4.3025 |
| independent_excluded_attributes | 13 | 1 | spearman_theta90 | Spearman-Average | 2.1158 | 2.1158 | 2.3022 | 3.0642 | 30.9504 |
| independent_excluded_attributes | 13 | 2 | hdbscan_mcs4pct | HDBSCAN | 3.2362 | 3.2002 | 3.1573 | 2.7299 | -18.5462 |
| independent_posthoc_outcomes | 3 | 1 | gmm_full_k3 | GMM | 1.4851 | 1.4819 | 1.5158 | 1.5858 | 6.3492 |
| independent_posthoc_outcomes | 3 | 1 | kmeans_k3 | K-Means | 1.4851 | 1.4824 | 1.5157 | 1.5858 | 6.3492 |
| independent_posthoc_outcomes | 3 | 3 | agglomerative_ward_k3 | Agglomerative (ward) | 1.9651 | 1.9612 | 1.9526 | 1.7397 | -12.9596 |
| independent_posthoc_outcomes | 3 | 4 | emeans_k3 | E-Means | 1.9724 | 1.9546 | 1.9319 | 1.5858 | -24.3821 |
| independent_posthoc_outcomes | 4 | 1 | emeans_k4 | E-Means | 1.5686 | 1.5668 | 1.5785 | 1.6312 | 3.8371 |
| independent_posthoc_outcomes | 4 | 2 | gmm_full_k4 | GMM | 1.6349 | 1.6347 | 1.6352 | 1.6312 | -0.2277 |
| independent_posthoc_outcomes | 4 | 3 | hdbscan_mcs12pct | HDBSCAN | 1.7842 | 1.7904 | 1.7616 | 1.6025 | -11.3374 |
| independent_posthoc_outcomes | 4 | 3 | hdbscan_mcs8pct | HDBSCAN | 1.7842 | 1.7904 | 1.7616 | 1.6025 | -11.3374 |
| independent_posthoc_outcomes | 4 | 5 | kmeans_k4 | K-Means | 1.8710 | 1.8138 | 1.7821 | 1.6312 | -14.7012 |
| independent_posthoc_outcomes | 4 | 6 | agglomerative_ward_k4 | Agglomerative (ward) | 1.9741 | 1.9823 | 1.9800 | 1.6653 | -18.5434 |
| independent_posthoc_outcomes | 5 | 1 | agglomerative_ward_k5 | Agglomerative (ward) | 1.6936 | 1.6968 | 1.6380 | 1.6751 | -1.1019 |
| independent_posthoc_outcomes | 5 | 2 | gmm_full_k5 | GMM | 1.7169 | 1.5929 | 1.9159 | 1.7861 | 3.8770 |
| independent_posthoc_outcomes | 5 | 3 | emeans_k5 | E-Means | 1.7559 | 1.7133 | 1.5891 | 1.7861 | 1.6946 |
| independent_posthoc_outcomes | 5 | 4 | kmeans_k5 | K-Means | 1.9686 | 2.0019 | 2.0831 | 1.7861 | -10.2157 |
| independent_posthoc_outcomes | 6 | 1 | gmm_full_k6 | GMM | 1.5069 | 1.4787 | 1.4797 | 1.5655 | 3.7476 |
| independent_posthoc_outcomes | 6 | 2 | agglomerative_ward_k6 | Agglomerative (ward) | 1.6038 | 1.6082 | 1.5418 | 1.6320 | 1.7298 |
| independent_posthoc_outcomes | 6 | 3 | emeans_k6 | E-Means | 1.8612 | 1.8898 | 1.8841 | 1.5655 | -18.8871 |
| independent_posthoc_outcomes | 6 | 3 | kmeans_k6 | K-Means | 1.8612 | 1.8914 | 1.8841 | 1.5655 | -18.8871 |
| independent_posthoc_outcomes | 6 | 5 | spearman_theta60 | Spearman-Average | 1.9709 | 1.9709 | 1.8460 | 1.6129 | -22.1961 |
| independent_posthoc_outcomes | 6 | 5 | spearman_theta70 | Spearman-Average | 1.9709 | 1.9709 | 1.8460 | 1.6129 | -22.1961 |
| independent_posthoc_outcomes | 8 | 1 | agglomerative_ward_k8 | Agglomerative (ward) | 1.4218 | 1.4218 | 1.3779 | 1.6167 | 12.0555 |
| independent_posthoc_outcomes | 8 | 2 | gmm_full_k8 | GMM | 1.4938 | 1.5184 | 1.5021 | 1.6005 | 6.6662 |
| independent_posthoc_outcomes | 8 | 3 | emeans_k8 | E-Means | 1.8099 | 1.8035 | 1.8221 | 1.6005 | -13.0822 |
| independent_posthoc_outcomes | 8 | 4 | kmeans_k8 | K-Means | 1.8279 | 1.8329 | 1.8591 | 1.6005 | -14.2093 |
| independent_posthoc_outcomes | 13 | 1 | hdbscan_mcs4pct | HDBSCAN | 1.8214 | 1.8372 | 1.8183 | 1.5832 | -15.0484 |
| independent_posthoc_outcomes | 13 | 2 | spearman_theta90 | Spearman-Average | 1.8525 | 1.8525 | 1.4658 | 1.6276 | -13.8130 |
| within_feature_space | 3 | 1 | gmm_full_k3 | GMM | 1.4030 | 1.4165 | 1.3455 | 1.8607 | 24.5957 |
| within_feature_space | 3 | 1 | kmeans_k3 | K-Means | 1.4030 | 1.4168 | 1.3470 | 1.8607 | 24.5957 |
| within_feature_space | 3 | 3 | agglomerative_ward_k3 | Agglomerative (ward) | 1.4039 | 1.4175 | 1.3485 | 1.8577 | 24.4295 |
| within_feature_space | 3 | 4 | emeans_k3 | E-Means | 1.4347 | 1.4510 | 1.4666 | 1.8607 | 22.8950 |
| within_feature_space | 4 | 1 | hdbscan_mcs12pct | HDBSCAN | 1.1330 | 1.1341 | 1.1444 | 1.6611 | 31.7908 |
| within_feature_space | 4 | 1 | hdbscan_mcs8pct | HDBSCAN | 1.1330 | 1.1341 | 1.1444 | 1.6611 | 31.7908 |
| within_feature_space | 4 | 3 | gmm_full_k4 | GMM | 1.1589 | 1.1623 | 1.1715 | 1.7097 | 32.2167 |
| within_feature_space | 4 | 4 | emeans_k4 | E-Means | 1.1591 | 1.1595 | 1.1702 | 1.7097 | 32.2060 |
| within_feature_space | 4 | 5 | agglomerative_ward_k4 | Agglomerative (ward) | 1.1656 | 1.1674 | 1.1779 | 1.5785 | 26.1596 |
| within_feature_space | 4 | 6 | kmeans_k4 | K-Means | 1.2272 | 1.2694 | 1.2950 | 1.7097 | 28.2174 |
| within_feature_space | 5 | 1 | kmeans_k5 | K-Means | 1.0488 | 1.0581 | 1.0912 | 1.5634 | 32.9150 |
| within_feature_space | 5 | 2 | agglomerative_ward_k5 | Agglomerative (ward) | 1.0568 | 1.0583 | 1.0679 | 1.5678 | 32.5943 |
| within_feature_space | 5 | 3 | gmm_full_k5 | GMM | 1.0585 | 1.1161 | 0.9137 | 1.5634 | 32.2931 |
| within_feature_space | 5 | 4 | emeans_k5 | E-Means | 1.1738 | 1.2206 | 1.2749 | 1.5634 | 24.9164 |
| within_feature_space | 6 | 1 | spearman_theta60 | Spearman-Average | 0.0785 | 0.0785 | 0.0683 | 0.2004 | 60.8332 |
| within_feature_space | 6 | 1 | spearman_theta70 | Spearman-Average | 0.0785 | 0.0785 | 0.0683 | 0.2004 | 60.8332 |
| within_feature_space | 6 | 3 | agglomerative_ward_k6 | Agglomerative (ward) | 0.9888 | 0.9924 | 1.0048 | 1.4801 | 33.1924 |
| within_feature_space | 6 | 4 | emeans_k6 | E-Means | 0.9893 | 1.0086 | 1.0862 | 1.4605 | 32.2603 |
| within_feature_space | 6 | 4 | kmeans_k6 | K-Means | 0.9893 | 1.0077 | 1.0849 | 1.4605 | 32.2603 |
| within_feature_space | 6 | 6 | gmm_full_k6 | GMM | 1.0230 | 1.0745 | 1.0193 | 1.4605 | 29.9539 |
| within_feature_space | 8 | 1 | kmeans_k8 | K-Means | 0.8554 | 0.8617 | 0.8945 | 1.2563 | 31.9089 |
| within_feature_space | 8 | 2 | emeans_k8 | E-Means | 0.8585 | 0.8622 | 0.8952 | 1.2563 | 31.6639 |
| within_feature_space | 8 | 3 | agglomerative_ward_k8 | Agglomerative (ward) | 0.8602 | 0.8652 | 0.8903 | 1.2339 | 30.2814 |
| within_feature_space | 8 | 4 | gmm_full_k8 | GMM | 0.9206 | 0.9551 | 0.9234 | 1.2563 | 26.7227 |
| within_feature_space | 13 | 1 | spearman_theta90 | Spearman-Average | 0.0029 | 0.0029 | 0.0022 | 0.0434 | 93.2334 |
| within_feature_space | 13 | 2 | hdbscan_mcs4pct | HDBSCAN | 0.7290 | 0.7322 | 0.7203 | 0.9817 | 25.7350 |

## 5. Per-Cluster Diagnostics (Where Representation Succeeds or Fails)

| config_name | view_name | cluster_id | representative_id | train_size | eval_size | status | median_distance | p90_distance | mean_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agglomerative_ward_k6 | independent_excluded_attributes | 4 | 20144 | 108 | 970 | ok | 10.9740 | 11.3427 | 10.4826 |
| agglomerative_ward_k6 | independent_excluded_attributes | 1 | 32351 | 314 | 2074 | ok | 1.4142 | 4.5481 | 1.9983 |
| agglomerative_ward_k6 | independent_excluded_attributes | 5 | 5454 | 243 | 1897 | ok | 2.4650 | 3.7821 | 2.4686 |
| agglomerative_ward_k6 | independent_excluded_attributes | 0 | 2158 | 434 | 3040 | ok | 2.4650 | 3.5078 | 2.8778 |
| agglomerative_ward_k6 | independent_excluded_attributes | 2 | 880 | 178 | 1080 | ok | 2.0189 | 3.5078 | 2.6512 |
| agglomerative_ward_k6 | independent_excluded_attributes | 3 | 2749 | 223 | 1549 | ok | 2.4495 | 3.1743 | 2.6001 |
| agglomerative_ward_k6 | independent_posthoc_outcomes | 0 | 2158 | 434 | 3040 | ok | 2.1014 | 2.9259 | 1.9525 |
| agglomerative_ward_k6 | independent_posthoc_outcomes | 5 | 5454 | 243 | 1897 | ok | 2.1806 | 2.8913 | 1.6590 |
| agglomerative_ward_k6 | independent_posthoc_outcomes | 4 | 20144 | 108 | 970 | ok | 1.2626 | 2.7465 | 1.4034 |
| agglomerative_ward_k6 | independent_posthoc_outcomes | 3 | 2749 | 223 | 1549 | ok | 2.1842 | 2.7158 | 1.7860 |
| agglomerative_ward_k6 | independent_posthoc_outcomes | 2 | 880 | 178 | 1080 | ok | 0.7984 | 2.5376 | 1.2359 |
| agglomerative_ward_k6 | independent_posthoc_outcomes | 1 | 32351 | 314 | 2074 | ok | 1.0220 | 2.4388 | 1.2139 |
| agglomerative_ward_k6 | within_feature_space | 2 | 880 | 178 | 1080 | ok | 1.0006 | 2.3032 | 1.1944 |
| agglomerative_ward_k6 | within_feature_space | 4 | 20144 | 108 | 970 | ok | 1.0527 | 2.0509 | 1.0901 |
| agglomerative_ward_k6 | within_feature_space | 0 | 2158 | 434 | 3040 | ok | 0.9006 | 1.9963 | 1.0340 |
| agglomerative_ward_k6 | within_feature_space | 1 | 32351 | 314 | 2074 | ok | 1.1051 | 1.6813 | 1.0965 |
| agglomerative_ward_k6 | within_feature_space | 5 | 5454 | 243 | 1897 | ok | 0.6425 | 1.2942 | 0.7621 |
| agglomerative_ward_k6 | within_feature_space | 3 | 2749 | 223 | 1549 | ok | 0.8839 | 1.2875 | 0.8516 |
| emeans_k6 | independent_excluded_attributes | 3 | 302 | 4130 | 1205 | ok | 2.8418 | 8.3758 | 3.6458 |
| emeans_k6 | independent_excluded_attributes | 2 | 3007 | 3434 | 987 | ok | 5.5031 | 6.0965 | 5.8251 |
| emeans_k6 | independent_excluded_attributes | 5 | 4480 | 8239 | 2392 | ok | 2.4650 | 3.7821 | 2.7841 |
| emeans_k6 | independent_excluded_attributes | 1 | 4031 | 6478 | 1786 | ok | 1.4142 | 3.2101 | 1.8226 |
| emeans_k6 | independent_excluded_attributes | 0 | 4142 | 5554 | 1602 | ok | 2.0000 | 2.8418 | 1.9952 |
| emeans_k6 | independent_excluded_attributes | 4 | 4420 | 9300 | 2638 | ok | 2.0000 | 2.8418 | 1.8954 |
| emeans_k6 | independent_posthoc_outcomes | 3 | 302 | 4130 | 1205 | ok | 3.0410 | 4.4532 | 3.2188 |
| emeans_k6 | independent_posthoc_outcomes | 4 | 4420 | 9300 | 2638 | ok | 2.2986 | 3.0178 | 2.2514 |
| emeans_k6 | independent_posthoc_outcomes | 0 | 4142 | 5554 | 1602 | ok | 2.1846 | 2.6573 | 1.7624 |
| emeans_k6 | independent_posthoc_outcomes | 1 | 4031 | 6478 | 1786 | ok | 1.1578 | 2.6292 | 1.3686 |
| emeans_k6 | independent_posthoc_outcomes | 5 | 4480 | 8239 | 2392 | ok | 2.1898 | 2.5189 | 1.6351 |
| emeans_k6 | independent_posthoc_outcomes | 2 | 3007 | 3434 | 987 | ok | 0.7385 | 2.2941 | 1.0683 |
| emeans_k6 | within_feature_space | 2 | 3007 | 3434 | 987 | ok | 1.5983 | 2.4133 | 1.5884 |
| emeans_k6 | within_feature_space | 3 | 302 | 4130 | 1205 | ok | 1.2728 | 2.2321 | 1.3397 |
| emeans_k6 | within_feature_space | 1 | 4031 | 6478 | 1786 | ok | 0.9958 | 1.4492 | 0.9783 |
| emeans_k6 | within_feature_space | 4 | 4420 | 9300 | 2638 | ok | 0.7922 | 1.4461 | 0.8720 |
| emeans_k6 | within_feature_space | 5 | 4480 | 8239 | 2392 | ok | 0.7737 | 1.4149 | 0.8683 |
| emeans_k6 | within_feature_space | 0 | 4142 | 5554 | 1602 | ok | 0.9272 | 1.3259 | 0.8705 |
| gmm_full_k5 | independent_excluded_attributes | 4 | 95 | 674 | 189 | ok | 2.0189 | 6.2328 | 2.9822 |
| gmm_full_k5 | independent_excluded_attributes | 3 | 361 | 8011 | 2266 | ok | 2.8418 | 5.8552 | 3.2951 |
| gmm_full_k5 | independent_excluded_attributes | 0 | 563 | 7477 | 2138 | ok | 2.4495 | 3.7821 | 2.6981 |
| gmm_full_k5 | independent_excluded_attributes | 1 | 7043 | 10182 | 2930 | ok | 2.0189 | 3.5078 | 2.4324 |
| gmm_full_k5 | independent_excluded_attributes | 2 | 2491 | 10791 | 3087 | ok | 2.4495 | 2.8418 | 2.5891 |
| gmm_full_k5 | independent_posthoc_outcomes | 4 | 95 | 674 | 189 | ok | 3.1423 | 4.5616 | 3.3664 |
| gmm_full_k5 | independent_posthoc_outcomes | 0 | 563 | 7477 | 2138 | ok | 1.6319 | 3.0145 | 1.6795 |
| gmm_full_k5 | independent_posthoc_outcomes | 2 | 2491 | 10791 | 3087 | ok | 1.4372 | 2.8186 | 1.5425 |
| gmm_full_k5 | independent_posthoc_outcomes | 3 | 361 | 8011 | 2266 | ok | 1.0244 | 2.5385 | 1.2829 |
| gmm_full_k5 | independent_posthoc_outcomes | 1 | 7043 | 10182 | 2930 | ok | 2.1926 | 2.4853 | 1.7080 |
| gmm_full_k5 | within_feature_space | 1 | 7043 | 10182 | 2930 | ok | 0.9594 | 2.2643 | 1.1439 |
| gmm_full_k5 | within_feature_space | 2 | 2491 | 10791 | 3087 | ok | 0.9101 | 2.1500 | 1.0674 |
| gmm_full_k5 | within_feature_space | 3 | 361 | 8011 | 2266 | ok | 1.1646 | 2.0251 | 1.2099 |
| gmm_full_k5 | within_feature_space | 0 | 563 | 7477 | 2138 | ok | 1.1038 | 1.9726 | 1.1473 |
| gmm_full_k5 | within_feature_space | 4 | 95 | 674 | 189 | ok | 0.0000 | 0.0000 | 0.0000 |
| hdbscan_mcs12pct | independent_excluded_attributes | 2 | 32351 | 655 | 2240 | ok | 1.4142 | 5.3111 | 2.0987 |
| hdbscan_mcs12pct | independent_excluded_attributes | 0 | 13004 | 832 | 2868 | ok | 3.5078 | 4.9684 | 3.7149 |
| hdbscan_mcs12pct | independent_excluded_attributes | 1 | 2158 | 848 | 3051 | ok | 2.4650 | 3.5078 | 2.8779 |
| hdbscan_mcs12pct | independent_excluded_attributes | 3 | 4942 | 665 | 2313 | ok | 2.0189 | 3.2101 | 2.5282 |
| hdbscan_mcs12pct | independent_posthoc_outcomes | 0 | 13004 | 832 | 2868 | ok | 2.2564 | 2.9343 | 1.9790 |
| hdbscan_mcs12pct | independent_posthoc_outcomes | 1 | 2158 | 848 | 3051 | ok | 2.1060 | 2.9259 | 1.9535 |
| hdbscan_mcs12pct | independent_posthoc_outcomes | 3 | 4942 | 665 | 2313 | ok | 2.2387 | 2.6934 | 1.8929 |
| hdbscan_mcs12pct | independent_posthoc_outcomes | 2 | 32351 | 655 | 2240 | ok | 1.0211 | 2.4485 | 1.2210 |
| hdbscan_mcs12pct | within_feature_space | 3 | 4942 | 665 | 2313 | ok | 1.1745 | 2.3619 | 1.2519 |
| hdbscan_mcs12pct | within_feature_space | 0 | 13004 | 832 | 2868 | ok | 0.9380 | 2.1869 | 1.0950 |
| hdbscan_mcs12pct | within_feature_space | 1 | 2158 | 848 | 3051 | ok | 0.9054 | 2.0403 | 1.0408 |
| hdbscan_mcs12pct | within_feature_space | 2 | 32351 | 655 | 2240 | ok | 1.1564 | 1.9259 | 1.1898 |
| kmeans_k5 | independent_excluded_attributes | 0 | 302 | 5199 | 1503 | ok | 2.4650 | 8.3758 | 3.5738 |
| kmeans_k5 | independent_excluded_attributes | 3 | 9851 | 6740 | 1865 | ok | 2.0000 | 3.5078 | 2.0980 |
| kmeans_k5 | independent_excluded_attributes | 4 | 2193 | 5727 | 1649 | ok | 2.4495 | 3.1743 | 2.4374 |
| kmeans_k5 | independent_excluded_attributes | 1 | 4321 | 9158 | 2638 | ok | 2.0000 | 2.8418 | 2.3253 |
| kmeans_k5 | independent_excluded_attributes | 2 | 10600 | 10311 | 2955 | ok | 2.0000 | 2.8284 | 1.9171 |
| kmeans_k5 | independent_posthoc_outcomes | 0 | 302 | 5199 | 1503 | ok | 3.0410 | 4.3497 | 3.1941 |
| kmeans_k5 | independent_posthoc_outcomes | 4 | 2193 | 5727 | 1649 | ok | 2.1202 | 2.9753 | 1.7173 |
| kmeans_k5 | independent_posthoc_outcomes | 1 | 4321 | 9158 | 2638 | ok | 1.8219 | 2.8032 | 1.5463 |
| kmeans_k5 | independent_posthoc_outcomes | 3 | 9851 | 6740 | 1865 | ok | 2.2152 | 2.5475 | 1.9869 |
| kmeans_k5 | independent_posthoc_outcomes | 2 | 10600 | 10311 | 2955 | ok | 2.2168 | 2.5204 | 1.9706 |
| kmeans_k5 | within_feature_space | 0 | 302 | 5199 | 1503 | ok | 2.0177 | 2.8349 | 1.6094 |
| kmeans_k5 | within_feature_space | 2 | 10600 | 10311 | 2955 | ok | 0.8733 | 1.8897 | 0.9910 |
| kmeans_k5 | within_feature_space | 1 | 4321 | 9158 | 2638 | ok | 0.8382 | 1.7862 | 0.9627 |
| kmeans_k5 | within_feature_space | 3 | 9851 | 6740 | 1865 | ok | 1.0202 | 1.5027 | 1.0066 |
| kmeans_k5 | within_feature_space | 4 | 2193 | 5727 | 1649 | ok | 0.9546 | 1.3510 | 0.8864 |
| spearman_theta80 | independent_excluded_attributes | 2 | 388 | 66 | 737 | ok | 2.0189 | 8.4944 | 3.0752 |
| spearman_theta80 | independent_excluded_attributes | 7 | 528 | 73 | 732 | ok | 2.0189 | 5.6819 | 2.7357 |
| spearman_theta80 | independent_excluded_attributes | 6 | 23 | 120 | 1247 | ok | 2.4650 | 4.0379 | 2.9473 |
| spearman_theta80 | independent_excluded_attributes | 1 | 63 | 154 | 1539 | ok | 1.4142 | 3.2101 | 1.8566 |
| spearman_theta80 | independent_excluded_attributes | 4 | 8 | 127 | 1311 | ok | 1.4142 | 3.2101 | 1.7804 |
| spearman_theta80 | independent_excluded_attributes | 8 | 531 | 140 | 1586 | ok | 2.0000 | 3.2101 | 2.0968 |
| spearman_theta80 | independent_excluded_attributes | 5 | 74 | 154 | 1683 | ok | 1.4409 | 2.8418 | 1.8833 |
| spearman_theta80 | independent_excluded_attributes | 3 | 125 | 165 | 1775 | ok | 1.4142 | 2.4650 | 1.5456 |
| spearman_theta80 | independent_excluded_attributes | 9 | 36440 | 1 | 0 | singleton_and_missing_in_eval | NaN | NaN | NaN |
| spearman_theta80 | independent_posthoc_outcomes | 1 | 63 | 154 | 1539 | ok | 2.3352 | 3.0203 | 2.2515 |
| spearman_theta80 | independent_posthoc_outcomes | 6 | 23 | 120 | 1247 | ok | 1.5008 | 3.0149 | 1.6023 |
| spearman_theta80 | independent_posthoc_outcomes | 4 | 8 | 127 | 1311 | ok | 2.2557 | 2.9511 | 2.2150 |
| spearman_theta80 | independent_posthoc_outcomes | 3 | 125 | 165 | 1775 | ok | 2.2155 | 2.7606 | 2.0780 |
| spearman_theta80 | independent_posthoc_outcomes | 8 | 531 | 140 | 1586 | ok | 2.1854 | 2.7425 | 1.7965 |
| spearman_theta80 | independent_posthoc_outcomes | 2 | 388 | 66 | 737 | ok | 1.2626 | 2.7254 | 1.3904 |
| spearman_theta80 | independent_posthoc_outcomes | 5 | 74 | 154 | 1683 | ok | 2.1821 | 2.6870 | 1.7562 |
| spearman_theta80 | independent_posthoc_outcomes | 7 | 528 | 73 | 732 | ok | 0.8844 | 2.4174 | 1.1461 |
| spearman_theta80 | independent_posthoc_outcomes | 9 | 36440 | 1 | 0 | singleton_and_missing_in_eval | NaN | NaN | NaN |
| spearman_theta80 | within_feature_space | 7 | 528 | 73 | 732 | ok | 0.0000 | 0.1835 | 0.0592 |
| spearman_theta80 | within_feature_space | 6 | 23 | 120 | 1247 | ok | 0.0000 | 0.0513 | 0.0083 |
| spearman_theta80 | within_feature_space | 2 | 388 | 66 | 737 | ok | 0.0000 | 0.0513 | 0.0082 |
| spearman_theta80 | within_feature_space | 1 | 63 | 154 | 1539 | ok | 0.0000 | 0.0000 | 0.0090 |
| spearman_theta80 | within_feature_space | 3 | 125 | 165 | 1775 | ok | 0.0000 | 0.0000 | 0.0027 |
| spearman_theta80 | within_feature_space | 4 | 8 | 127 | 1311 | ok | 0.0000 | 0.0000 | 0.0071 |
| spearman_theta80 | within_feature_space | 5 | 74 | 154 | 1683 | ok | 0.0000 | 0.0000 | 0.0006 |
| spearman_theta80 | within_feature_space | 8 | 531 | 140 | 1586 | ok | 0.0000 | 0.0000 | 0.0015 |
| spearman_theta80 | within_feature_space | 9 | 36440 | 1 | 0 | singleton_and_missing_in_eval | NaN | NaN | NaN |

## 6. Locked Final Holdout Verification (10% `predict` Split)

Configurations below were selected strictly on the 70%/20% development split using `within_feature_space` scores only (independent views were never used during selection), then evaluated once on the untouched 10% holdout split.

| config_name | model_name | view_name | is_independent_view | n_representatives | train_assigned_fraction | eval_assigned_fraction | assigned_sample_weighted_median | assigned_sample_weighted_p90 | assigned_cluster_avg_median | nearest_rep_sample_weighted_mean | baseline_random_per_cluster_nearest_mean | baseline_global_random_nearest_mean | gain_nearest_vs_global_random_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agglomerative_ward_k6 | Agglomerative (ward) | within_feature_space | No | 6 | 1.0000 | 1.0000 | 0.9356 | 1.8141 | 0.9236 | 0.9962 | 1.2902 | 1.4797 | 32.6733 |
| agglomerative_ward_k6 | Agglomerative (ward) | independent_posthoc_outcomes | Yes | 6 | 1.0000 | 1.0000 | 1.6462 | 2.7635 | 1.5515 | 1.5900 | 1.6157 | 1.6285 | 2.3617 |
| agglomerative_ward_k6 | Agglomerative (ward) | independent_excluded_attributes | Yes | 6 | 1.0000 | 1.0000 | 2.4650 | 8.4988 | 3.6305 | 3.2693 | 2.7758 | 2.8084 | -16.4102 |
| emeans_k6 | E-Means | within_feature_space | No | 6 | 1.0000 | 1.0000 | 0.9559 | 2.0002 | 1.0607 | 0.9959 | 1.2865 | 1.4651 | 32.0270 |
| emeans_k6 | E-Means | independent_posthoc_outcomes | Yes | 6 | 1.0000 | 1.0000 | 2.1948 | 3.0576 | 1.9303 | 1.8519 | 1.5233 | 1.5596 | -18.7415 |
| emeans_k6 | E-Means | independent_excluded_attributes | Yes | 6 | 1.0000 | 1.0000 | 2.0189 | 5.5031 | 2.6412 | 2.6184 | 2.7616 | 2.9217 | 10.3812 |
| gmm_full_k5 | GMM | within_feature_space | No | 5 | 1.0000 | 1.0000 | 1.0306 | 2.1339 | 0.8329 | 1.0662 | 1.3564 | 1.5670 | 31.9586 |
| gmm_full_k5 | GMM | independent_posthoc_outcomes | Yes | 5 | 1.0000 | 1.0000 | 1.5866 | 2.7814 | 1.9186 | 1.7047 | 1.7550 | 1.7791 | 4.1804 |
| gmm_full_k5 | GMM | independent_excluded_attributes | Yes | 5 | 1.0000 | 1.0000 | 2.4495 | 3.7821 | 2.3557 | 2.7030 | 2.7932 | 2.7652 | 2.2517 |
| hdbscan_mcs12pct | HDBSCAN | within_feature_space | No | 4 | 1.0000 | 0.9862 | 1.0627 | 2.1495 | 1.0514 | 1.1392 | 1.4801 | 1.6676 | 31.6852 |
| hdbscan_mcs12pct | HDBSCAN | independent_posthoc_outcomes | Yes | 4 | 1.0000 | 0.9862 | 2.1548 | 2.8254 | 1.9254 | 1.7885 | 1.6918 | 1.5951 | -12.1265 |
| hdbscan_mcs12pct | HDBSCAN | independent_excluded_attributes | Yes | 4 | 1.0000 | 0.9862 | 2.4650 | 4.7629 | 2.3515 | 2.8333 | 3.0923 | 2.9597 | 4.2719 |
| kmeans_k5 | K-Means | within_feature_space | No | 5 | 1.0000 | 1.0000 | 0.9742 | 2.0509 | 1.1408 | 1.0542 | 1.4020 | 1.5670 | 32.7254 |
| kmeans_k5 | K-Means | independent_posthoc_outcomes | Yes | 5 | 1.0000 | 1.0000 | 2.2151 | 3.1247 | 2.2924 | 1.9706 | 1.6338 | 1.7791 | -10.7656 |
| kmeans_k5 | K-Means | independent_excluded_attributes | Yes | 5 | 1.0000 | 1.0000 | 2.0000 | 3.5078 | 2.1829 | 2.3570 | 2.6783 | 2.7652 | 14.7645 |
| spearman_theta80 | Spearman-Average | within_feature_space | No | 9 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0090 | 0.0140 | 0.1308 | 93.1273 |
| spearman_theta80 | Spearman-Average | independent_posthoc_outcomes | Yes | 9 | 1.0000 | 1.0000 | 2.1932 | 2.8414 | 1.8498 | 1.8581 | 1.7291 | 1.6350 | -13.6407 |
| spearman_theta80 | Spearman-Average | independent_excluded_attributes | Yes | 9 | 1.0000 | 1.0000 | 2.0000 | 3.5078 | 1.7733 | 2.1131 | 3.0761 | 2.8669 | 26.2940 |

