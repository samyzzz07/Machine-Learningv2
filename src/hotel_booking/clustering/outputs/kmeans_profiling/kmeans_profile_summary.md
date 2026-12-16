# Optuna-Tuned K-Means (4D) — Cluster Profile Report

- **Model:** `KMeans` (`{'n_clusters': 6, 'init': 'k-means++', 'n_init': 30, 'max_iter': 400, 'tol': 1.5339162591163623e-06, 'algorithm': 'lloyd'}`)
- **Validation Metrics (4D, n=10,610):** Silhouette = **`0.4175`**, Davies-Bouldin = **`1.0543`**, Calinski-Harabasz = **`5059.40`**.
- **Train vs. Validation Share Stability (TV Drift):** `0.0076` *(0 = identical proportions)*
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, and `ReservedRoomType` were **never** used during clustering; shown strictly post-hoc.

## Booking Personas

### Cluster 0 — High-Risk Advance Weekday (15.1%, n = 1,602)
- **Booking Behavior:** Mean Lead Time `102.0` days (median `74`), `2.35` nights, Weekend stay `0%`, Special Requests `0%` (avg `0.00`), Guests `1.96`.
- **Dominant Categories:** Segment = `Online TA (51%)`, Meal = `BB (78%)`, Room = `A (74%)`, Customer = `Transient (74%)`.
- **Post-Hoc Outcomes:** Mean ADR `€108.14` (median `€100.00`), Est. Stay Revenue `€253.91`, Cancellation Rate **`45.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`68d`, Nights=`2`, Guests=`1`, Segment=`Online TA`, Room=`A`, ADR=`€73.90`.
- **Recommended Action:** Booked far ahead with zero special requests (~46% cancel rate); apply deposits, reminders & overbooking buffers.

### Cluster 1 — Last-Minute Weekend Getaways (9.2%, n = 976)
- **Booking Behavior:** Mean Lead Time `8.2` days (median `4`), `2.06` nights, Weekend stay `100%`, Special Requests `45%` (avg `0.62`), Guests `1.80`.
- **Dominant Categories:** Segment = `Online TA (56%)`, Meal = `BB (74%)`, Room = `A (80%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€108.24` (median `€100.00`), Est. Stay Revenue `€221.53`, Cancellation Rate **`16.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`4d`, Nights=`2`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€155.00`.
- **Recommended Action:** Short notice, low cancel risk; target with weekend upsells & mobile express check-in.

### Cluster 2 — High-Risk Advance Long Weekend (22.5%, n = 2,389)
- **Booking Behavior:** Mean Lead Time `97.6` days (median `79`), `4.26` nights, Weekend stay `100%`, Special Requests `0%` (avg `0.00`), Guests `2.04`.
- **Dominant Categories:** Segment = `Online TA (57%)`, Meal = `BB (79%)`, Room = `A (70%)`, Customer = `Transient (83%)`.
- **Post-Hoc Outcomes:** Mean ADR `€108.29` (median `€99.45`), Est. Stay Revenue `€461.97`, Cancellation Rate **`46.2%`**.
- **Typical Real Booking (Medoid):** LeadTime=`70d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€74.80`.
- **Recommended Action:** Booked far ahead with zero special requests (~46% cancel rate); apply deposits, reminders & overbooking buffers.

### Cluster 3 — Engaged Advance Long Weekend (25.0%, n = 2,652)
- **Booking Behavior:** Mean Lead Time `94.7` days (median `71`), `4.23` nights, Weekend stay `100%`, Special Requests `100%` (avg `1.42`), Guests `2.18`.
- **Dominant Categories:** Segment = `Online TA (85%)`, Meal = `BB (76%)`, Room = `A (66%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€116.86` (median `€112.50`), Est. Stay Revenue `€490.36`, Cancellation Rate **`23.7%`**.
- **Typical Real Booking (Medoid):** LeadTime=`66d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`D`, ADR=`€95.46`.
- **Recommended Action:** High ADR & moderate-low cancel risk; prioritize special-request fulfillment & loyalty perks.

### Cluster 4 — Last-Minute Short Weekday (11.4%, n = 1,205)
- **Booking Behavior:** Mean Lead Time `3.1` days (median `1`), `1.33` nights, Weekend stay `0%`, Special Requests `40%` (avg `0.55`), Guests `1.76`.
- **Dominant Categories:** Segment = `Online TA (47%)`, Meal = `BB (78%)`, Room = `A (77%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€104.70` (median `€98.00`), Est. Stay Revenue `€144.37`, Cancellation Rate **`12.9%`**.
- **Typical Real Booking (Medoid):** LeadTime=`2d`, Nights=`1`, Guests=`2`, Segment=`Corporate`, Room=`A`, ADR=`€75.00`.
- **Recommended Action:** Likely urgent business/transit stays; lowest cancellation risk, keep flexible direct rates.

### Cluster 5 — Engaged Advance Weekday (16.8%, n = 1,786)
- **Booking Behavior:** Mean Lead Time `84.8` days (median `55`), `2.46` nights, Weekend stay `0%`, Special Requests `100%` (avg `1.37`), Guests `2.11`.
- **Dominant Categories:** Segment = `Online TA (83%)`, Meal = `BB (74%)`, Room = `A (70%)`, Customer = `Transient (84%)`.
- **Post-Hoc Outcomes:** Mean ADR `€117.30` (median `€112.67`), Est. Stay Revenue `€286.18`, Cancellation Rate **`23.6%`**.
- **Typical Real Booking (Medoid):** LeadTime=`53d`, Nights=`2`, Guests=`3`, Segment=`Online TA`, Room=`D`, ADR=`€159.30`.
- **Recommended Action:** High ADR & moderate-low cancel risk; prioritize special-request fulfillment & loyalty perks.

## Train vs. Validation Share Stability

| Cluster | Persona | train_share_pct | val_share_pct | share_diff_pct | train_LeadTime | val_LeadTime | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | High-Risk Advance Weekday | 14.96 | 15.1 | 0.14 | 102.29 | 102.05 | 107.16 | 108.14 | 45.79 | 45.76 |
| 1 | Last-Minute Weekend Getaways | 9.2 | 9.2 | 0.0 | 8.51 | 8.22 | 107.38 | 108.24 | 14.88 | 16.39 |
| 2 | High-Risk Advance Long Weekend | 22.14 | 22.52 | 0.38 | 100.34 | 97.62 | 108.59 | 108.29 | 45.26 | 46.21 |
| 3 | Engaged Advance Long Weekend | 25.14 | 25.0 | -0.15 | 97.18 | 94.67 | 116.58 | 116.86 | 25.78 | 23.72 |
| 4 | Last-Minute Short Weekday | 11.12 | 11.36 | 0.24 | 2.98 | 3.06 | 100.2 | 104.7 | 11.26 | 12.86 |
| 5 | Engaged Advance Weekday | 17.44 | 16.83 | -0.61 | 85.0 | 84.76 | 119.56 | 117.3 | 23.73 | 23.63 |