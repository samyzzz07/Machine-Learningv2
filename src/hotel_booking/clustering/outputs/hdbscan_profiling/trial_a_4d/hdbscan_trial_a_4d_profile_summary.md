# HDBSCAN (4D Trial A) — Cluster Profile Report

- **Model:** `sklearn.cluster.HDBSCAN` (`{'min_cluster_size_frac': 0.0759152103463657, 'min_samples': 30, 'cluster_selection_method': 'leaf', 'metric': 'euclidean', 'alpha': 1.0187906217433662, 'sample_size': 8000}`)
- **Validation Metrics (n=10,610):** `k=6`, Silhouette = **`0.3549`**, Davies-Bouldin = **`1.0389`**, Calinski-Harabasz = **`4402.70`**.
- **Training Sample Noise (-1):** `7.09%` | **Train vs. Validation TV Drift:** `0.0057`.
- **Leakage Control:** `ADR` and `IsCanceled` were **never** used in clustering; shown strictly post-hoc.

## Booking Personas

### Cluster 0 — Engaged Advance Weekday (21.2%, n = 2,249)
- **Booking Behavior:** Mean Lead Time `67.8` days (median `35`), `2.23` nights, Weekend stay `0%`, Special Requests `100%` (avg `1.37`), Guests `2.06`.
- **Dominant Categories:** Segment = `Online TA (79%)`, Meal = `BB (74%)`, Room = `A (72%)`, Customer = `Transient (86%)`.
- **Post-Hoc Outcomes:** Mean ADR `€115.56` (median `€111.00`), Est. Stay Revenue `€258.78`, Cancellation Rate **`20.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`29d`, Nights=`2`, Guests=`2`, Segment=`Corporate`, Room=`A`, ADR=`€85.00`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment & loyalty offers.

### Cluster 1 — High-Risk Advance Long Weekend (26.3%, n = 2,792)
- **Booking Behavior:** Mean Lead Time `84.9` days (median `63`), `4.00` nights, Weekend stay `100%`, Special Requests `0%` (avg `0.00`), Guests `1.99`.
- **Dominant Categories:** Segment = `Online TA (55%)`, Meal = `BB (79%)`, Room = `A (72%)`, Customer = `Transient (82%)`.
- **Post-Hoc Outcomes:** Mean ADR `€107.51` (median `€99.00`), Est. Stay Revenue `€431.85`, Cancellation Rate **`42.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`41d`, Nights=`3`, Guests=`2`, Segment=`Offline TA/TO`, Room=`A`, ADR=`€80.00`.
- **Recommended Action:** Booked ahead with few/no requests and elevated cancel rate; apply deposits & reminders.

### Cluster 2 — High-Risk Advance Weekday (13.2%, n = 1,399)
- **Booking Behavior:** Mean Lead Time `109.9` days (median `88`), `2.59` nights, Weekend stay `0%`, Special Requests `0%` (avg `0.00`), Guests `1.98`.
- **Dominant Categories:** Segment = `Online TA (52%)`, Meal = `BB (78%)`, Room = `A (73%)`, Customer = `Transient (75%)`.
- **Post-Hoc Outcomes:** Mean ADR `€107.55` (median `€99.90`), Est. Stay Revenue `€278.45`, Cancellation Rate **`45.5%`**.
- **Typical Real Booking (Medoid):** LeadTime=`45d`, Nights=`3`, Guests=`3`, Segment=`Direct`, Room=`D`, ADR=`€127.20`.
- **Recommended Action:** Booked ahead with few/no requests and elevated cancel rate; apply deposits & reminders.

### Cluster 3 — Short-Notice 1-Night Stays (10.2%, n = 1,083)
- **Booking Behavior:** Mean Lead Time `11.7` days (median `3`), `1.16` nights, Weekend stay `13%`, Special Requests `2%` (avg `0.02`), Guests `1.70`.
- **Dominant Categories:** Segment = `Online TA (39%)`, Meal = `BB (78%)`, Room = `A (78%)`, Customer = `Transient (83%)`.
- **Post-Hoc Outcomes:** Mean ADR `€104.06` (median `€97.00`), Est. Stay Revenue `€124.15`, Cancellation Rate **`21.3%`**.
- **Typical Real Booking (Medoid):** LeadTime=`8d`, Nights=`1`, Guests=`3`, Segment=`Online TA`, Room=`D`, ADR=`€154.00`.
- **Recommended Action:** Urgent/short-notice weekday bookings with lower cancel risk; keep flexible direct rates.

### Cluster 4 — Engaged Advance Long Weekend (13.6%, n = 1,443)
- **Booking Behavior:** Mean Lead Time `105.2` days (median `86`), `5.40` nights, Weekend stay `100%`, Special Requests `100%` (avg `1.46`), Guests `2.20`.
- **Dominant Categories:** Segment = `Online TA (85%)`, Meal = `BB (78%)`, Room = `A (62%)`, Customer = `Transient (90%)`.
- **Post-Hoc Outcomes:** Mean ADR `€114.04` (median `€109.65`), Est. Stay Revenue `€615.74`, Cancellation Rate **`24.7%`**.
- **Typical Real Booking (Medoid):** LeadTime=`65d`, Nights=`5`, Guests=`3`, Segment=`Direct`, Room=`E`, ADR=`€131.75`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment & loyalty offers.

### Cluster 5 — Engaged Advance Short Weekend (15.5%, n = 1,644)
- **Booking Behavior:** Mean Lead Time `62.8` days (median `32`), `2.60` nights, Weekend stay `100%`, Special Requests `100%` (avg `1.39`), Guests `2.10`.
- **Dominant Categories:** Segment = `Online TA (82%)`, Meal = `BB (73%)`, Room = `A (71%)`, Customer = `Transient (85%)`.
- **Post-Hoc Outcomes:** Mean ADR `€118.84` (median `€115.00`), Est. Stay Revenue `€311.37`, Cancellation Rate **`19.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`54d`, Nights=`3`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€73.50`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment & loyalty offers.

## Training Sample: Noise (-1) vs. Clustered Bookings

| Group | n_bookings | share_pct | LeadTime_mean | TotalNights_mean | HasWeekend_pct | HasSpecialReq_pct | TotalGuests_mean | ADR_mean_posthoc | CancelRate_pct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clustered (>=0) | 7433 | 92.91 | 79.24 | 3.21 | 53.85 | 46.99 | 2.03 | 111.7 | 30.8 |
| Noise (-1) | 567 | 7.09 | 50.26 | 2.43 | 94.71 | 94.71 | 1.94 | 107.77 | 16.75 |

## Train vs. Validation Share Stability

| Cluster | Persona | train_share_pct | val_share_pct | share_diff_pct | train_LeadTime | val_LeadTime | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Weekday | 21.44 | 21.2 | -0.24 | 69.64 | 67.83 | 117.33 | 115.56 | 20.59 | 20.45 |
| 1 | High-Risk Advance Long Weekend | 26.05 | 26.31 | 0.27 | 86.91 | 84.87 | 107.76 | 107.51 | 41.73 | 42.77 |
| 2 | High-Risk Advance Weekday | 13.02 | 13.19 | 0.17 | 111.1 | 109.87 | 106.83 | 107.55 | 46.04 | 45.46 |
| 3 | Short-Notice 1-Night Stays | 10.44 | 10.21 | -0.23 | 10.51 | 11.66 | 98.97 | 104.06 | 18.91 | 21.33 |
| 4 | Engaged Advance Long Weekend | 13.7 | 13.6 | -0.1 | 107.34 | 105.17 | 115.02 | 114.04 | 27.23 | 24.67 |
| 5 | Engaged Advance Short Weekend | 15.36 | 15.49 | 0.13 | 65.51 | 62.8 | 117.45 | 118.84 | 20.37 | 19.83 |
