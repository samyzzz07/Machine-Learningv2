# 2D PCA K-Means Clustering — Cluster Profile Report

- **Model:** `KMeans` (`k=5`, `k-means++`, `n_init=30`, `lloyd`) trained in **2D PCA** space.
- **PCA Explained Variance (fit on train only):** `67.57%` (`PC1=42.62%`, `PC2=24.95%`).
- **Validation Metrics (2D PCA, n=10,610):** Silhouette = **`0.5457`**, Davies-Bouldin = **`0.5775`**, Calinski-Harabasz = **`15643.27`**.
- **Train vs. Validation Share Stability (TV Drift):** `0.0057`.
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, and `ReservedRoomType` were **never** used in training; shown strictly post-hoc.

## Booking Personas (2D PCA Space)

### Cluster 0 — High-Risk Advance Weekday (18.4%, n = 1,958)
- **Booking Behavior:** Mean Lead Time `82.7` days (median `54`), `2.46` nights, Weekend stay `34%`, Special Requests `0%` (avg `0.00`), Guests `1.91`.
- **Dominant Categories:** Segment = `Online TA (49%)`, Meal = `BB (78%)`, Room = `A (77%)`, Customer = `Transient (76%)`.
- **Post-Hoc Outcomes:** Mean ADR `€106.57` (median `€98.10`), Est. Stay Revenue `€263.05`, Cancellation Rate **`40.2%`**.
- **Typical Real Booking (Medoid):** LeadTime=`18d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€79.00`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; use deposits & pre-arrival reminders.

### Cluster 1 — Engaged Advance Weekday (23.0%, n = 2,441)
- **Booking Behavior:** Mean Lead Time `48.8` days (median `21`), `1.97` nights, Weekend stay `17%`, Special Requests `100%` (avg `1.37`), Guests `2.04`.
- **Dominant Categories:** Segment = `Online TA (78%)`, Meal = `BB (73%)`, Room = `A (72%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€115.84` (median `€112.50`), Est. Stay Revenue `€230.72`, Cancellation Rate **`18.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`6d`, Nights=`3`, Guests=`1`, Segment=`Complementary`, Room=`A`, ADR=`€0.00`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty offers.

### Cluster 2 — Engaged Advance Long Weekend (27.3%, n = 2,901)
- **Booking Behavior:** Mean Lead Time `99.5` days (median `75`), `4.24` nights, Weekend stay `92%`, Special Requests `100%` (avg `1.43`), Guests `2.17`.
- **Dominant Categories:** Segment = `Online TA (84%)`, Meal = `BB (76%)`, Room = `A (66%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€116.19` (median `€111.60`), Est. Stay Revenue `€489.22`, Cancellation Rate **`23.6%`**.
- **Typical Real Booking (Medoid):** LeadTime=`136d`, Nights=`3`, Guests=`3`, Segment=`Direct`, Room=`D`, ADR=`€163.20`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty offers.

### Cluster 3 — High-Risk Advance Long Weekend (20.8%, n = 2,208)
- **Booking Behavior:** Mean Lead Time `101.3` days (median `83`), `4.49` nights, Weekend stay `99%`, Special Requests `0%` (avg `0.00`), Guests `2.05`.
- **Dominant Categories:** Segment = `Online TA (58%)`, Meal = `BB (79%)`, Room = `A (69%)`, Customer = `Transient (83%)`.
- **Post-Hoc Outcomes:** Mean ADR `€108.08` (median `€99.30`), Est. Stay Revenue `€485.73`, Cancellation Rate **`46.0%`**.
- **Typical Real Booking (Medoid):** LeadTime=`78d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`D`, ADR=`€105.61`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; use deposits & pre-arrival reminders.

### Cluster 4 — Last-Minute Short Stays (10.4%, n = 1,102)
- **Booking Behavior:** Mean Lead Time `16.1` days (median `3`), `1.20` nights, Weekend stay `7%`, Special Requests `1%` (avg `0.01`), Guests `1.73`.
- **Dominant Categories:** Segment = `Online TA (41%)`, Meal = `BB (77%)`, Room = `A (77%)`, Customer = `Transient (83%)`.
- **Post-Hoc Outcomes:** Mean ADR `€105.26` (median `€98.00`), Est. Stay Revenue `€129.03`, Cancellation Rate **`23.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`8d`, Nights=`1`, Guests=`3`, Segment=`Online TA`, Room=`D`, ADR=`€154.00`.
- **Recommended Action:** Urgent/short-notice bookings with low cancellation risk; preserve direct flexible rates.

## Train vs. Validation Share Stability

| Cluster | Persona | train_share_pct | val_share_pct | share_diff_pct | train_LeadTime | val_LeadTime | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | High-Risk Advance Weekday | 18.23 | 18.45 | 0.22 | 82.66 | 82.71 | 105.87 | 106.57 | 39.97 | 40.19 |
| 1 | Engaged Advance Weekday | 22.81 | 23.01 | 0.2 | 49.87 | 48.79 | 116.89 | 115.84 | 18.31 | 18.76 |
| 2 | Engaged Advance Long Weekend | 27.72 | 27.34 | -0.38 | 102.18 | 99.46 | 116.47 | 116.19 | 25.61 | 23.58 |
| 3 | High-Risk Advance Long Weekend | 20.66 | 20.81 | 0.15 | 104.71 | 101.26 | 108.42 | 108.08 | 45.41 | 46.01 |
| 4 | Last-Minute Short Stays | 10.58 | 10.39 | -0.19 | 14.07 | 16.06 | 100.26 | 105.26 | 20.47 | 23.41 |