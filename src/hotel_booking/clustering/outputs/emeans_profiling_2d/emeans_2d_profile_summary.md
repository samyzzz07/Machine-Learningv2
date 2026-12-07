# 2D PCA E-Means Clustering — Cluster Profile Report

- **Model:** `EMeans` (`k=5`, `batch_size=256`, `decay=0.571262`, `max_epochs=5`, `steps=730`) trained strictly on the 70% training split in **2D PCA** space.
- **PCA Explained Variance (fit on train only):** `67.57%` (`PC1=42.62%`, `PC2=24.95%`).
- **Validation Metrics (2D PCA, n = 10,610):** Silhouette = **`0.5457`**, Davies-Bouldin = **`0.5775`**, Calinski-Harabasz = **`15643.27`**, 4D-Space Ref. Silhouette = **`0.3349`**.
- **E-Means Loss & Speed Diagnostics:** Val 2D MSE = **`0.3903`** (Finalized Train Checkpoint MSE = `0.3740`), Fit Time = **`0.214s`**, Val Predict Latency = **`2.00 ms`**.
- **Centroid Boundary Tightness:** Mean Dist to Centroid = **`0.5255`**, Mean Margin = **`0.6465`**, Borderline (`margin < 0.15`) = **`6.11%`**.
- **Split Stability (TV Drift):** Train vs. Validation = **`0.0056`**, Train vs. Holdout (10%) = **`0.0073`**.
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, `ReservedRoomType`, `CustomerType`, and `DepositType` were **never** used in training; shown strictly post-hoc.

## Booking Personas (2D PCA Space)

### Cluster 0 — Engaged Advance Long Weekend (27.3%, n = 2,901)
- **Booking Behavior:** Mean Lead Time `99.5` days (median `75`), `4.24` nights, Weekend stay `92%`, Special Requests `100%` (avg `1.43`), Guests `2.17`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (84%)`, Meal = `BB (76%)`, Room = `A (66%)`, Customer = `Transient (87%)`, Deposit = `No Deposit (100%)`.
- **2D E-Means Centroid Geometry:** Mean MSE = `0.3905` (90th pct `1.02`), Mean Dist = `0.5172`, Borderline (`margin < 0.15`) = `4.2%`, Primary Neighbor = `C4 (High-Risk Advance Long Weekend)` (`59.5%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€116.19` (median `€111.60`), Est. Stay Revenue `€489.22`, Cancellation Rate **`23.6%`**.
- **Typical Real Booking (Medoid):** LeadTime=`136d`, Nights=`3`, Guests=`3`, Segment=`Direct`, Room=`D`, ADR=`€163.20`, SqLoss=`0.0024`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty perks.

### Cluster 1 — Last-Minute Short Stays (10.4%, n = 1,102)
- **Booking Behavior:** Mean Lead Time `16.1` days (median `3`), `1.20` nights, Weekend stay `7%`, Special Requests `1%` (avg `0.01`), Guests `1.73`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (41%)`, Meal = `BB (77%)`, Room = `A (77%)`, Customer = `Transient (83%)`, Deposit = `No Deposit (99%)`.
- **2D E-Means Centroid Geometry:** Mean MSE = `0.3749` (90th pct `0.58`), Mean Dist = `0.5146`, Borderline (`margin < 0.15`) = `6.9%`, Primary Neighbor = `C3 (High-Risk Advance Weekday)` (`99.0%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€105.26` (median `€98.00`), Est. Stay Revenue `€129.03`, Cancellation Rate **`23.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`8d`, Nights=`1`, Guests=`3`, Segment=`Online TA`, Room=`D`, ADR=`€154.00`, SqLoss=`0.0036`.
- **Recommended Action:** Urgent/short-notice bookings with low cancellation risk; preserve direct flexible rates and streamlined check-in.

### Cluster 2 — Engaged Advance Weekday (23.0%, n = 2,441)
- **Booking Behavior:** Mean Lead Time `48.8` days (median `21`), `1.97` nights, Weekend stay `17%`, Special Requests `100%` (avg `1.37`), Guests `2.04`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (78%)`, Meal = `BB (73%)`, Room = `A (72%)`, Customer = `Transient (87%)`, Deposit = `No Deposit (100%)`.
- **2D E-Means Centroid Geometry:** Mean MSE = `0.6248` (90th pct `1.38`), Mean Dist = `0.6825`, Borderline (`margin < 0.15`) = `9.1%`, Primary Neighbor = `C0 (Engaged Advance Long Weekend)` (`50.6%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€115.84` (median `€112.50`), Est. Stay Revenue `€230.72`, Cancellation Rate **`18.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`6d`, Nights=`3`, Guests=`1`, Segment=`Complementary`, Room=`A`, ADR=`€0.00`, SqLoss=`0.0042`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty perks.

### Cluster 3 — High-Risk Advance Weekday (18.4%, n = 1,958)
- **Booking Behavior:** Mean Lead Time `82.7` days (median `54`), `2.46` nights, Weekend stay `34%`, Special Requests `0%` (avg `0.00`), Guests `1.91`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (49%)`, Meal = `BB (78%)`, Room = `A (77%)`, Customer = `Transient (76%)`, Deposit = `No Deposit (95%)`.
- **2D E-Means Centroid Geometry:** Mean MSE = `0.2618` (90th pct `0.57`), Mean Dist = `0.4698`, Borderline (`margin < 0.15`) = `7.5%`, Primary Neighbor = `C1 (Last-Minute Short Stays)` (`50.6%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€106.57` (median `€98.10`), Est. Stay Revenue `€263.05`, Cancellation Rate **`40.2%`**.
- **Typical Real Booking (Medoid):** LeadTime=`18d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€79.00`, SqLoss=`0.0004`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; apply tiered deposits, pre-arrival reminders, and overbooking buffers.

### Cluster 4 — High-Risk Advance Long Weekend (20.8%, n = 2,208)
- **Booking Behavior:** Mean Lead Time `101.3` days (median `83`), `4.49` nights, Weekend stay `99%`, Special Requests `0%` (avg `0.00`), Guests `2.05`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (58%)`, Meal = `BB (79%)`, Room = `A (69%)`, Customer = `Transient (83%)`, Deposit = `No Deposit (97%)`.
- **2D E-Means Centroid Geometry:** Mean MSE = `0.2526` (90th pct `0.63`), Mean Dist = `0.4179`, Borderline (`margin < 0.15`) = `3.7%`, Primary Neighbor = `C3 (High-Risk Advance Weekday)` (`79.6%` runner-up share).
- **Post-Hoc Outcomes:** Mean ADR `€108.08` (median `€99.30`), Est. Stay Revenue `€485.73`, Cancellation Rate **`46.0%`**.
- **Typical Real Booking (Medoid):** LeadTime=`77d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`D`, ADR=`€129.60`, SqLoss=`0.0000`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; apply tiered deposits, pre-arrival reminders, and overbooking buffers.

## 2D Centroid Dispersion & Boundary Geometry

| Cluster | Persona | mse_loss_mean | sq_loss_p90 | dist_to_centroid_mean | mean_margin | borderline_lt15_pct | top_runnerup_cluster | top_runnerup_persona | closest_centroid_dist |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Long Weekend | 0.3905 | 1.0197 | 0.5172 | 0.6942 | 4.21 | 4 | High-Risk Advance Long Weekend | 1.9797 |
| 1 | Last-Minute Short Stays | 0.3749 | 0.5803 | 0.5146 | 0.6478 | 6.9 | 3 | High-Risk Advance Weekday | 1.6502 |
| 2 | Engaged Advance Weekday | 0.6248 | 1.3808 | 0.6825 | 0.5832 | 9.09 | 0 | Engaged Advance Long Weekend | 2.0579 |
| 3 | High-Risk Advance Weekday | 0.2618 | 0.5662 | 0.4698 | 0.5849 | 7.51 | 1 | Last-Minute Short Stays | 1.6095 |
| 4 | High-Risk Advance Long Weekend | 0.2526 | 0.6261 | 0.4179 | 0.7077 | 3.67 | 3 | High-Risk Advance Weekday | 1.6095 |

## Train vs. Validation vs. Holdout Stability

| Cluster | Persona | train_share_pct | val_share_pct | holdout_share_pct | val_minus_train_pct | train_mse_loss | val_mse_loss | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc | holdout_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Long Weekend | 27.72 | 27.34 | 28.24 | -0.38 | 0.3999 | 0.3905 | 116.19 | 25.61 | 23.58 | 24.17 |
| 1 | Last-Minute Short Stays | 10.57 | 10.39 | 10.73 | -0.19 | 0.393 | 0.3749 | 105.26 | 20.48 | 23.41 | 19.86 |
| 2 | Engaged Advance Weekday | 22.81 | 23.01 | 22.51 | 0.2 | 0.591 | 0.6248 | 115.84 | 18.31 | 18.76 | 17.67 |
| 3 | High-Risk Advance Weekday | 18.2 | 18.45 | 17.78 | 0.25 | 0.2552 | 0.2618 | 106.57 | 40.0 | 40.19 | 40.93 |
| 4 | High-Risk Advance Long Weekend | 20.69 | 20.81 | 20.75 | 0.12 | 0.2597 | 0.2526 | 108.08 | 45.36 | 46.01 | 45.14 |