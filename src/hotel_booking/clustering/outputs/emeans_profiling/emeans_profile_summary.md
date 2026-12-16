# Optuna-Tuned E-Means Clustering — Cluster Profile Report

- **Saved Artifact:** `emeans_optuna_model.pkl` *(loaded directly, zero retraining)*
- **E-Means Hyperparameters:** `{'n_clusters': 7, 'batch_size': 256, 'decay': 0.645775, 'max_epochs': 7, 'n_steps': 1022, 'n_revived': 0}`
- **Clustering Features:** `['LeadTime', 'TotalNights', 'HasWeekend', 'HasSpecialReq']` (space: `raw`)
- **Validation Set Metrics (n = 10,610):** Silhouette = **`0.4041`**, Davies-Bouldin = **`1.0496`**, Calinski-Harabasz = **`4658.52`**, Val MSE = **`1.1018`** (Val Inertia = `11690.4`).
- **E-Means Training & Speed Diagnostics:** Finalized Train Checkpoint MSE = **`1.0867`**, EMA Steps = `1022`, Revived Clusters = `0`, Validation Predict Latency = **`2.24 ms`**.
- **Centroid Boundary Tightness:** Mean Distance to Centroid = **`0.9517`**, Mean Relative Margin = **`0.5145`**, Borderline (`margin < 0.15`) = **`6.62%`**.
- **Split Stability (TV Drift):** Train vs. Validation = **`0.0087`**, Train vs. Holdout (10%) = **`0.0071`** *(0 = identical cluster proportions)*.
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, `ReservedRoomType`, `CustomerType`, and `DepositType` were **never** used during clustering; they are reported strictly post-hoc for business interpretation.

## Booking Personas

### Cluster 0 — Engaged Advance Long Weekend (24.0%, n = 2,549)
- **Booking Behavior:** Mean Lead Time `96.2` days (median `72`), `4.29` nights, Weekend stay `100%`, Special Requests `100%` (avg `1.42`), Guests `2.18`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (85%)`, Meal = `BB (76%)`, Room = `A (65%)`, Customer = `Transient (87%)`, Deposit = `No Deposit (100%)`.
- **E-Means Centroid Geometry:** Mean MSE = `0.8815` (90th pct `1.89`), Mean Dist = `0.8337`, Borderline (`margin < 0.15`) = `3.3%`, Primary Neighbor = `C4 (High-Risk Advance Long Weekend)` (`51.9%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€116.72` (median `€112.50`), Est. Stay Revenue `€497.29`, Cancellation Rate **`24.2%`**.
- **Typical Real Booking (Medoid):** LeadTime=`69d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€135.90`, SqLoss=`0.0000`.
- **Recommended Action:** Highest ADR & strong guest commitment (~24% cancel vs ~46% unengaged); protect revenue via pre-arrival request confirmation and loyalty perks.

### Cluster 1 — High-Risk Advance Short Weekend (5.3%, n = 560)
- **Booking Behavior:** Mean Lead Time `79.7` days (median `55`), `1.56` nights, Weekend stay `100%`, Special Requests `19%` (avg `0.28`), Guests `1.94`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (60%)`, Meal = `BB (70%)`, Room = `A (79%)`, Customer = `Transient (80%)`, Deposit = `No Deposit (95%)`.
- **E-Means Centroid Geometry:** Mean MSE = `1.1903` (90th pct `3.19`), Mean Dist = `0.9939`, Borderline (`margin < 0.15`) = `11.2%`, Primary Neighbor = `C4 (High-Risk Advance Long Weekend)` (`59.3%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€109.81` (median `€100.00`), Est. Stay Revenue `€171.97`, Cancellation Rate **`40.7%`**.
- **Typical Real Booking (Medoid):** LeadTime=`55d`, Nights=`2`, Guests=`2`, Segment=`Groups`, Room=`A`, ADR=`€75.00`, SqLoss=`0.2801`.
- **Recommended Action:** Booked ~2.5-3.5 months ahead with few/no requests (~41-46% cancel rate); apply tiered deposit rules, pre-arrival reconfirmation nudges, and overbooking buffers.

### Cluster 2 — Engaged Advance Weekday (16.8%, n = 1,786)
- **Booking Behavior:** Mean Lead Time `84.8` days (median `55`), `2.46` nights, Weekend stay `0%`, Special Requests `100%` (avg `1.37`), Guests `2.11`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (83%)`, Meal = `BB (74%)`, Room = `A (70%)`, Customer = `Transient (84%)`, Deposit = `No Deposit (100%)`.
- **E-Means Centroid Geometry:** Mean MSE = `1.0802` (90th pct `2.09`), Mean Dist = `0.9586`, Borderline (`margin < 0.15`) = `4.0%`, Primary Neighbor = `C5 (High-Risk Advance Weekday)` (`54.1%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€117.30` (median `€112.67`), Est. Stay Revenue `€286.18`, Cancellation Rate **`23.6%`**.
- **Typical Real Booking (Medoid):** LeadTime=`53d`, Nights=`2`, Guests=`3`, Segment=`Online TA`, Room=`D`, ADR=`€159.30`, SqLoss=`0.0432`.
- **Recommended Action:** Highest ADR & strong guest commitment (~24% cancel vs ~46% unengaged); protect revenue via pre-arrival request confirmation and loyalty perks.

### Cluster 3 — Last-Minute Short Weekday (11.4%, n = 1,205)
- **Booking Behavior:** Mean Lead Time `3.1` days (median `1`), `1.33` nights, Weekend stay `0%`, Special Requests `40%` (avg `0.55`), Guests `1.76`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (47%)`, Meal = `BB (78%)`, Room = `A (77%)`, Customer = `Transient (87%)`, Deposit = `No Deposit (100%)`.
- **E-Means Centroid Geometry:** Mean MSE = `1.7079` (90th pct `2.51`), Mean Dist = `1.2596`, Borderline (`margin < 0.15`) = `15.8%`, Primary Neighbor = `C6 (Last-Minute Weekend Getaways)` (`40.9%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€104.70` (median `€98.00`), Est. Stay Revenue `€144.37`, Cancellation Rate **`12.9%`**.
- **Typical Real Booking (Medoid):** LeadTime=`2d`, Nights=`1`, Guests=`2`, Segment=`Corporate`, Room=`A`, ADR=`€75.00`, SqLoss=`0.6212`.
- **Recommended Action:** Urgent ~1-2 night weekday/transit trips with very low cancellation risk; preserve flexible direct rates and corporate/mobile fast-track check-in.

### Cluster 4 — High-Risk Advance Long Weekend (19.5%, n = 2,073)
- **Booking Behavior:** Mean Lead Time `96.0` days (median `78`), `4.61` nights, Weekend stay `100%`, Special Requests `0%` (avg `0.00`), Guests `2.04`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (58%)`, Meal = `BB (80%)`, Room = `A (69%)`, Customer = `Transient (84%)`, Deposit = `No Deposit (98%)`.
- **E-Means Centroid Geometry:** Mean MSE = `0.7830` (90th pct `1.61`), Mean Dist = `0.7878`, Borderline (`margin < 0.15`) = `2.3%`, Primary Neighbor = `C1 (High-Risk Advance Short Weekend)` (`60.4%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€108.11` (median `€99.30`), Est. Stay Revenue `€500.01`, Cancellation Rate **`45.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`68d`, Nights=`4`, Guests=`2`, Segment=`Direct`, Room=`D`, ADR=`€102.85`, SqLoss=`0.0164`.
- **Recommended Action:** Booked ~2.5-3.5 months ahead with few/no requests (~41-46% cancel rate); apply tiered deposit rules, pre-arrival reconfirmation nudges, and overbooking buffers.

### Cluster 5 — High-Risk Advance Weekday (15.1%, n = 1,602)
- **Booking Behavior:** Mean Lead Time `102.0` days (median `74`), `2.35` nights, Weekend stay `0%`, Special Requests `0%` (avg `0.00`), Guests `1.96`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (51%)`, Meal = `BB (78%)`, Room = `A (74%)`, Customer = `Transient (74%)`, Deposit = `No Deposit (94%)`.
- **E-Means Centroid Geometry:** Mean MSE = `0.9177` (90th pct `1.88`), Mean Dist = `0.8653`, Borderline (`margin < 0.15`) = `3.9%`, Primary Neighbor = `C2 (Engaged Advance Weekday)` (`46.5%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€108.14` (median `€100.00`), Est. Stay Revenue `€253.91`, Cancellation Rate **`45.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`68d`, Nights=`2`, Guests=`1`, Segment=`Online TA`, Room=`A`, ADR=`€73.90`, SqLoss=`0.0412`.
- **Recommended Action:** Booked ~2.5-3.5 months ahead with few/no requests (~41-46% cancel rate); apply tiered deposit rules, pre-arrival reconfirmation nudges, and overbooking buffers.

### Cluster 6 — Last-Minute Weekend Getaways (7.9%, n = 835)
- **Booking Behavior:** Mean Lead Time `4.0` days (median `3`), `2.43` nights, Weekend stay `100%`, Special Requests `52%` (avg `0.71`), Guests `1.83`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (56%)`, Meal = `BB (77%)`, Room = `A (78%)`, Customer = `Transient (86%)`, Deposit = `No Deposit (100%)`.
- **E-Means Centroid Geometry:** Mean MSE = `2.0313` (90th pct `2.87`), Mean Dist = `1.3978`, Borderline (`margin < 0.15`) = `22.0%`, Primary Neighbor = `C0 (Engaged Advance Long Weekend)` (`35.8%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€109.16` (median `€101.36`), Est. Stay Revenue `€263.34`, Cancellation Rate **`11.9%`**.
- **Typical Real Booking (Medoid):** LeadTime=`3d`, Nights=`2`, Guests=`1`, Segment=`Online TA`, Room=`A`, ADR=`€89.50`, SqLoss=`0.9976`.
- **Recommended Action:** Lowest cancellation risk (~12%) on short-notice weekend stays; drive incremental revenue with mobile express check-in and weekend add-ons.

## Centroid Dispersion & Boundary Geometry

| Cluster | Persona | mse_loss_mean | sq_loss_p90 | dist_to_centroid_mean | mean_margin | borderline_lt15_pct | top_runnerup_cluster | top_runnerup_persona | closest_centroid_dist |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Long Weekend | 0.8815 | 1.8896 | 0.8337 | 0.5828 | 3.26 | 4 | High-Risk Advance Long Weekend | 2.0044 |
| 1 | High-Risk Advance Short Weekend | 1.1903 | 3.1862 | 0.9939 | 0.422 | 11.25 | 4 | High-Risk Advance Long Weekend | 1.7733 |
| 2 | Engaged Advance Weekday | 1.0802 | 2.0945 | 0.9586 | 0.533 | 4.03 | 5 | High-Risk Advance Weekday | 2.0068 |
| 3 | Last-Minute Short Weekday | 1.7079 | 2.5114 | 1.2596 | 0.4131 | 15.77 | 6 | Last-Minute Weekend Getaways | 2.205 |
| 4 | High-Risk Advance Long Weekend | 0.783 | 1.6088 | 0.7878 | 0.5399 | 2.32 | 1 | High-Risk Advance Short Weekend | 1.7733 |
| 5 | High-Risk Advance Weekday | 0.9177 | 1.8758 | 0.8653 | 0.5722 | 3.87 | 2 | Engaged Advance Weekday | 2.0068 |
| 6 | Last-Minute Weekend Getaways | 2.0313 | 2.8707 | 1.3978 | 0.3011 | 22.04 | 0 | Engaged Advance Long Weekend | 1.9984 |

## Train vs. Validation vs. Holdout Stability

| Cluster | Persona | train_share_pct | val_share_pct | holdout_share_pct | val_minus_train_pct | train_mse_loss | val_mse_loss | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc | holdout_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Long Weekend | 24.28 | 24.02 | 24.17 | -0.26 | 0.887 | 0.8815 | 116.72 | 25.91 | 24.21 | 24.26 |
| 1 | High-Risk Advance Short Weekend | 5.27 | 5.28 | 5.56 | 0.01 | 1.171 | 1.1903 | 109.81 | 38.56 | 40.71 | 40.0 |
| 2 | Engaged Advance Weekday | 17.44 | 16.83 | 17.64 | -0.61 | 1.0492 | 1.0802 | 117.3 | 23.73 | 23.63 | 22.76 |
| 3 | Last-Minute Short Weekday | 11.12 | 11.36 | 11.35 | 0.24 | 1.673 | 1.7079 | 104.7 | 11.26 | 12.86 | 10.3 |
| 4 | High-Risk Advance Long Weekend | 19.29 | 19.54 | 19.23 | 0.25 | 0.8004 | 0.783 | 108.11 | 45.21 | 45.78 | 44.9 |
| 5 | High-Risk Advance Weekday | 14.96 | 15.1 | 14.67 | 0.14 | 0.9186 | 0.9177 | 108.14 | 45.79 | 45.76 | 47.04 |
| 6 | Last-Minute Weekend Getaways | 7.63 | 7.87 | 7.39 | 0.24 | 2.0796 | 2.0313 | 109.16 | 10.77 | 11.86 | 10.46 |