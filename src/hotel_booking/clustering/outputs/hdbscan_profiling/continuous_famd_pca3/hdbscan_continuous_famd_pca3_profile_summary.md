# HDBSCAN (New Continuous FAMD+PCA3) — Cluster Profile Report

- **Model:** `sklearn.cluster.HDBSCAN` (`{'min_cluster_size_frac': 0.13930737955931255, 'min_samples': 20, 'cluster_selection_method': 'eom', 'metric': 'euclidean', 'alpha': 1.2965619333375702, 'sample_size': 5000}`)
- **Validation Metrics (n=10,610):** `k=3`, Silhouette = **`0.3283`**, Davies-Bouldin = **`1.1171`**, Calinski-Harabasz = **`4421.05`**.
- **Training Sample Noise (-1):** `15.30%` | **Train vs. Validation TV Drift:** `0.0020`.
- **Leakage Control:** `ADR` and `IsCanceled` were **never** used in clustering; shown strictly post-hoc.

## Booking Personas

### Cluster 0 — Broad Leisure Long Weekend (54.0%, n = 5,730)
- **Booking Behavior:** Mean Lead Time `85.3` days (median `62`), `4.01` nights, Weekend stay `99%`, Special Requests `50%` (avg `0.69`), Guests `2.08`.
- **Dominant Categories:** Segment = `Online TA (70%)`, Meal = `BB (77%)`, Room = `A (69%)`, Customer = `Transient (86%)`.
- **Post-Hoc Outcomes:** Mean ADR `€112.00` (median `€105.30`), Est. Stay Revenue `€449.56`, Cancellation Rate **`32.3%`**.
- **Typical Real Booking (Medoid):** LeadTime=`117d`, Nights=`3`, Guests=`1`, Segment=`Direct`, Room=`A`, ADR=`€108.00`.
- **Recommended Action:** Large mixed-engagement leisure segment; personalize pre-arrival offers to boost retention.

### Cluster 1 — Engaged Advance Weekday (22.4%, n = 2,380)
- **Booking Behavior:** Mean Lead Time `62.3` days (median `30`), `2.08` nights, Weekend stay `9%`, Special Requests `100%` (avg `1.44`), Guests `2.07`.
- **Dominant Categories:** Segment = `Online TA (82%)`, Meal = `BB (72%)`, Room = `A (71%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€116.51` (median `€114.00`), Est. Stay Revenue `€245.70`, Cancellation Rate **`20.6%`**.
- **Typical Real Booking (Medoid):** LeadTime=`39d`, Nights=`2`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€130.60`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment & loyalty offers.

### Cluster 2 — High-Risk Advance Weekday (23.6%, n = 2,500)
- **Booking Behavior:** Mean Lead Time `69.5` days (median `36`), `2.09` nights, Weekend stay `4%`, Special Requests `3%` (avg `0.03`), Guests `1.85`.
- **Dominant Categories:** Segment = `Online TA (43%)`, Meal = `BB (80%)`, Room = `A (77%)`, Customer = `Transient (73%)`.
- **Post-Hoc Outcomes:** Mean ADR `€105.65` (median `€98.00`), Est. Stay Revenue `€220.57`, Cancellation Rate **`34.5%`**.
- **Typical Real Booking (Medoid):** LeadTime=`35d`, Nights=`2`, Guests=`2`, Segment=`Offline TA/TO`, Room=`A`, ADR=`€89.00`.
- **Recommended Action:** Booked ahead with few/no requests and elevated cancel rate; apply deposits & reminders.

## Training Sample: Noise (-1) vs. Clustered Bookings

| Group | n_bookings | share_pct | LeadTime_mean | TotalNights_mean | HasWeekend_pct | HasSpecialReq_pct | TotalGuests_mean | ADR_mean_posthoc | CancelRate_pct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clustered (>=0) | 4235 | 84.7 | 71.35 | 3.15 | 57.47 | 49.19 | 2.05 | 113.47 | 31.71 |
| Noise (-1) | 765 | 15.3 | 101.69 | 3.36 | 49.54 | 57.12 | 1.91 | 100.94 | 21.7 |

## Train vs. Validation Share Stability

| Cluster | Persona | train_share_pct | val_share_pct | share_diff_pct | train_LeadTime | val_LeadTime | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Broad Leisure Long Weekend | 53.87 | 54.01 | 0.13 | 87.43 | 85.31 | 112.04 | 112.0 | 32.73 | 32.29 |
| 1 | Engaged Advance Weekday | 22.63 | 22.43 | -0.2 | 64.04 | 62.32 | 117.97 | 116.51 | 20.43 | 20.59 |
| 2 | High-Risk Advance Weekday | 23.5 | 23.56 | 0.07 | 69.37 | 69.48 | 103.0 | 105.65 | 33.42 | 34.52 |
