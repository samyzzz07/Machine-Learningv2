# 2D PCA Agglomerative Clustering — Cluster Profile Report

- **Model:** `Agglomerative` (`ward/euclidean`, `k=5`, `sample_size=2000`) trained in **2D PCA** space.
- **PCA Explained Variance (fit on train only):** `67.57%` (`PC1=42.62%`, `PC2=24.95%`).
- **Validation Metrics (2D PCA, n=10,610):** Silhouette = **`0.5413`**, Davies-Bouldin = **`0.5792`**, Calinski-Harabasz = **`15524.66`**.
- **Train vs. Validation Share Stability (TV Drift):** `0.0043`.
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, and `ReservedRoomType` were **never** used in training; shown strictly post-hoc.

## Booking Personas (2D PCA Space)

### Cluster 0 — Engaged Advance Long Weekend (28.3%, n = 3,003)
- **Booking Behavior:** Mean Lead Time `99.7` days (median `76`), `4.19` nights, Weekend stay `90%`, Special Requests `100%` (avg `1.42`), Guests `2.17`.
- **Dominant Categories:** Segment = `Online TA (84%)`, Meal = `BB (76%)`, Room = `A (67%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€116.10` (median `€111.31`), Est. Stay Revenue `€483.51`, Cancellation Rate **`23.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`104d`, Nights=`3`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€88.01`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty offers.

### Cluster 1 — High-Risk Advance Mixed-Week (19.8%, n = 2,099)
- **Booking Behavior:** Mean Lead Time `81.0` days (median `53`), `2.51` nights, Weekend stay `38%`, Special Requests `0%` (avg `0.00`), Guests `1.91`.
- **Dominant Categories:** Segment = `Online TA (49%)`, Meal = `BB (79%)`, Room = `A (77%)`, Customer = `Transient (76%)`.
- **Post-Hoc Outcomes:** Mean ADR `€106.80` (median `€98.32`), Est. Stay Revenue `€267.63`, Cancellation Rate **`40.0%`**.
- **Typical Real Booking (Medoid):** LeadTime=`10d`, Nights=`5`, Guests=`2`, Segment=`Online TA`, Room=`D`, ADR=`€160.00`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; use deposits & pre-arrival reminders.

### Cluster 2 — Engaged Advance Weekday (22.1%, n = 2,339)
- **Booking Behavior:** Mean Lead Time `46.2` days (median `20`), `1.93` nights, Weekend stay `16%`, Special Requests `100%` (avg `1.37`), Guests `2.04`.
- **Dominant Categories:** Segment = `Online TA (78%)`, Meal = `BB (73%)`, Room = `A (72%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€115.94` (median `€113.00`), Est. Stay Revenue `€226.78`, Cancellation Rate **`18.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`22d`, Nights=`2`, Guests=`1`, Segment=`Online TA`, Room=`A`, ADR=`€95.00`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty offers.

### Cluster 3 — High-Risk Advance Long Weekend (19.3%, n = 2,049)
- **Booking Behavior:** Mean Lead Time `104.4` days (median `86`), `4.61` nights, Weekend stay `100%`, Special Requests `0%` (avg `0.00`), Guests `2.06`.
- **Dominant Categories:** Segment = `Online TA (58%)`, Meal = `BB (79%)`, Room = `A (69%)`, Customer = `Transient (84%)`.
- **Post-Hoc Outcomes:** Mean ADR `€108.01` (median `€99.24`), Est. Stay Revenue `€499.40`, Cancellation Rate **`46.5%`**.
- **Typical Real Booking (Medoid):** LeadTime=`127d`, Nights=`4`, Guests=`1`, Segment=`Offline TA/TO`, Room=`A`, ADR=`€80.00`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; use deposits & pre-arrival reminders.

### Cluster 4 — Last-Minute Short Stays (10.6%, n = 1,120)
- **Booking Behavior:** Mean Lead Time `17.3` days (median `4`), `1.21` nights, Weekend stay `7%`, Special Requests `1%` (avg `0.01`), Guests `1.74`.
- **Dominant Categories:** Segment = `Online TA (41%)`, Meal = `BB (77%)`, Room = `A (77%)`, Customer = `Transient (82%)`.
- **Post-Hoc Outcomes:** Mean ADR `€105.21` (median `€98.00`), Est. Stay Revenue `€129.21`, Cancellation Rate **`24.0%`**.
- **Typical Real Booking (Medoid):** LeadTime=`6d`, Nights=`1`, Guests=`1`, Segment=`Corporate`, Room=`D`, ADR=`€110.00`.
- **Recommended Action:** Urgent/short-notice bookings with the lowest cancellation risk; preserve direct flexible rates.

## Train vs. Validation Share Stability

| Cluster | Persona | train_share_pct | val_share_pct | share_diff_pct | train_LeadTime | val_LeadTime | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Long Weekend | 28.58 | 28.3 | -0.27 | 102.28 | 99.72 | 116.45 | 116.1 | 25.58 | 23.38 |
| 1 | High-Risk Advance Mixed-Week | 19.57 | 19.78 | 0.21 | 81.5 | 80.99 | 105.99 | 106.8 | 39.63 | 40.02 |
| 2 | Engaged Advance Weekday | 21.96 | 22.05 | 0.08 | 47.68 | 46.24 | 116.89 | 115.94 | 18.05 | 18.81 |
| 3 | High-Risk Advance Long Weekend | 19.17 | 19.31 | 0.14 | 107.68 | 104.36 | 108.5 | 108.01 | 46.19 | 46.46 |
| 4 | Last-Minute Short Stays | 10.71 | 10.56 | -0.16 | 14.88 | 17.32 | 100.41 | 105.21 | 20.71 | 24.02 |