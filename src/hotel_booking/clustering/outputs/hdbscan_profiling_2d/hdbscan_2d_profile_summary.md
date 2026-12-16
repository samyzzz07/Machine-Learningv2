# 2D PCA HDBSCAN Clustering — Cluster Profile Report

- **Model:** `sklearn.cluster.HDBSCAN` (`leaf`, `min_cluster_size=500`, `min_samples=30`, `sample_size=5000`) trained in **2D PCA** space.
- **PCA Explained Variance (fit on train only):** `67.57%` (`PC1=42.62%`, `PC2=24.95%`).
- **Validation Metrics (2D PCA, n=10,610):** `k=4`, Silhouette = **`0.5466`**, Davies-Bouldin = **`0.6461`**, Calinski-Harabasz = **`14423.06`**.
- **Training Sample Noise (-1):** `11.02%` | **Train vs. Validation TV Drift:** `0.0032`.
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, and `ReservedRoomType` were **never** used in training; shown strictly post-hoc.

## Booking Personas (2D PCA Space)

### Cluster 0 — Engaged Advance Weekday (23.9%, n = 2,530)
- **Booking Behavior:** Mean Lead Time `50.8` days (median `22`), `1.99` nights, Weekend stay `17%`, Special Requests `100%` (avg `1.37`), Guests `2.04`.
- **Dominant Categories:** Segment = `Online TA (78%)`, Meal = `BB (73%)`, Room = `A (72%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€115.22` (median `€111.80`), Est. Stay Revenue `€233.33`, Cancellation Rate **`18.9%`**.
- **Typical Real Booking (Medoid):** LeadTime=`44d`, Nights=`2`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€89.10`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty offers.

### Cluster 1 — Engaged Advance Long Weekend (26.6%, n = 2,823)
- **Booking Behavior:** Mean Lead Time `98.9` days (median `75`), `4.27` nights, Weekend stay `94%`, Special Requests `100%` (avg `1.43`), Guests `2.17`.
- **Dominant Categories:** Segment = `Online TA (84%)`, Meal = `BB (76%)`, Room = `A (66%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€116.31` (median `€112.00`), Est. Stay Revenue `€493.12`, Cancellation Rate **`23.5%`**.
- **Typical Real Booking (Medoid):** LeadTime=`43d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€74.80`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty offers.

### Cluster 2 — High-Risk Advance Long Weekend (24.6%, n = 2,610)
- **Booking Behavior:** Mean Lead Time `97.9` days (median `79`), `4.26` nights, Weekend stay `95%`, Special Requests `0%` (avg `0.00`), Guests `2.03`.
- **Dominant Categories:** Segment = `Online TA (57%)`, Meal = `BB (79%)`, Room = `A (70%)`, Customer = `Transient (82%)`.
- **Post-Hoc Outcomes:** Mean ADR `€107.59` (median `€99.00`), Est. Stay Revenue `€459.10`, Cancellation Rate **`45.5%`**.
- **Typical Real Booking (Medoid):** LeadTime=`44d`, Nights=`4`, Guests=`1`, Segment=`Corporate`, Room=`E`, ADR=`€135.40`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; use deposits & pre-arrival reminders.

### Cluster 3 — High-Risk Advance Weekday (24.9%, n = 2,647)
- **Booking Behavior:** Mean Lead Time `55.8` days (median `23`), `1.87` nights, Weekend stay `17%`, Special Requests `0%` (avg `0.00`), Guests `1.83`.
- **Dominant Categories:** Segment = `Online TA (45%)`, Meal = `BB (77%)`, Room = `A (77%)`, Customer = `Transient (79%)`.
- **Post-Hoc Outcomes:** Mean ADR `€106.73` (median `€98.00`), Est. Stay Revenue `€200.79`, Cancellation Rate **`33.0%`**.
- **Typical Real Booking (Medoid):** LeadTime=`41d`, Nights=`2`, Guests=`2`, Segment=`Groups`, Room=`A`, ADR=`€62.00`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; use deposits & pre-arrival reminders.

## Training Sample: Noise (-1) vs. Clustered Bookings

| Group | n_bookings | share_pct | LeadTime_mean | TotalNights_mean | HasWeekend_pct | HasSpecialReq_pct | TotalGuests_mean | ADR_mean_posthoc | CancelRate_pct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clustered (>=0) | 4449 | 88.98 | 81.16 | 3.23 | 56.1 | 52.03 | 2.06 | 112.78 | 31.89 |
| Noise (-1) | 551 | 11.02 | 34.29 | 2.81 | 57.53 | 37.21 | 1.8 | 101.6 | 16.33 |

## Train vs. Validation Share Stability

| Cluster | Persona | train_share_pct | val_share_pct | share_diff_pct | train_LeadTime | val_LeadTime | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Weekday | 23.71 | 23.85 | 0.14 | 52.15 | 50.77 | 116.4 | 115.22 | 18.61 | 18.89 |
| 1 | Engaged Advance Long Weekend | 26.92 | 26.61 | -0.32 | 101.53 | 98.9 | 116.44 | 116.31 | 25.52 | 23.52 |
| 2 | High-Risk Advance Long Weekend | 24.55 | 24.6 | 0.05 | 101.04 | 97.94 | 107.94 | 107.59 | 44.43 | 45.48 |
| 3 | High-Risk Advance Weekday | 24.82 | 24.95 | 0.13 | 53.95 | 55.77 | 104.0 | 106.73 | 31.91 | 33.02 |
