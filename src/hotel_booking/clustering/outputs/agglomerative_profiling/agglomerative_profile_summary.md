# Optuna-Tuned Agglomerative Clustering — Cluster Profile Report

- **Model:** `Agglomerative` (`{'n_clusters': 6, 'linkage': 'ward', 'metric': 'euclidean', 'sample_size': 2000, 'connectivity_neighbors': 0}`)
- **Validation Set Size:** `10,610` unseen bookings (20% split)
- **Train vs. Validation Share Stability (TV Drift):** `0.0071` *(0 = identical proportions)*
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, and `ReservedRoomType` were **never** used during clustering; they are shown strictly post-hoc for interpretation.

## Booking Personas

### Cluster 0 — Engaged Advance Weekday (19.6%, n = 2,074)
- **Booking Behavior:** Mean Lead Time `73.5` days (median `40`), `2.32` nights, Weekend stay `0%`, Special Requests `100%` (avg `1.38`), Guests `2.08`.
- **Dominant Categories:** Segment = `Online TA (81%)`, Meal = `BB (74%)`, Room = `A (71%)`, Customer = `Transient (85%)`.
- **Post-Hoc Outcomes:** Mean ADR `€116.44` (median `€111.60`), Est. Stay Revenue `€270.50`, Cancellation Rate **`21.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`30d`, Nights=`2`, Guests=`2`, Segment=`Online TA`, Room=`F`, ADR=`€75.15`.
- **Recommended Action:** High ADR & moderate-low cancel risk; guests invest in requests—prioritize fulfillment & loyalty perks.

### Cluster 1 — Last-Minute Weekend Getaways (10.3%, n = 1,090)
- **Booking Behavior:** Mean Lead Time `16.1` days (median `5`), `1.90` nights, Weekend stay `100%`, Special Requests `45%` (avg `0.63`), Guests `1.82`.
- **Dominant Categories:** Segment = `Online TA (58%)`, Meal = `BB (74%)`, Room = `A (79%)`, Customer = `Transient (86%)`.
- **Post-Hoc Outcomes:** Mean ADR `€109.79` (median `€101.53`), Est. Stay Revenue `€208.54`, Cancellation Rate **`18.3%`**.
- **Typical Real Booking (Medoid):** LeadTime=`8d`, Nights=`2`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€111.50`.
- **Recommended Action:** Short notice, low cancel risk; target with weekend upsells & mobile express check-in.

### Cluster 2 — Engaged Advance Long Weekend (24.4%, n = 2,592)
- **Booking Behavior:** Mean Lead Time `95.5` days (median `71`), `4.30` nights, Weekend stay `100%`, Special Requests `100%` (avg `1.42`), Guests `2.18`.
- **Dominant Categories:** Segment = `Online TA (85%)`, Meal = `BB (76%)`, Room = `A (65%)`, Customer = `Transient (87%)`.
- **Post-Hoc Outcomes:** Mean ADR `€116.77` (median `€112.50`), Est. Stay Revenue `€498.65`, Cancellation Rate **`23.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`64d`, Nights=`4`, Guests=`3`, Segment=`Online TA`, Room=`D`, ADR=`€130.05`.
- **Recommended Action:** High ADR & moderate-low cancel risk; guests invest in requests—prioritize fulfillment & loyalty perks.

### Cluster 3 — High-Risk Advance Long Weekend (22.0%, n = 2,335)
- **Booking Behavior:** Mean Lead Time `97.4` days (median `79`), `4.36` nights, Weekend stay `100%`, Special Requests `0%` (avg `0.00`), Guests `2.04`.
- **Dominant Categories:** Segment = `Online TA (57%)`, Meal = `BB (79%)`, Room = `A (70%)`, Customer = `Transient (83%)`.
- **Post-Hoc Outcomes:** Mean ADR `€107.89` (median `€99.00`), Est. Stay Revenue `€471.30`, Cancellation Rate **`46.1%`**.
- **Typical Real Booking (Medoid):** LeadTime=`59d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`D`, ADR=`€112.20`.
- **Recommended Action:** Booked far ahead with zero special requests (~46% cancel rate); apply deposit/reminder nudges & overbooking buffers.

### Cluster 4 — High-Risk Advance Weekday (14.9%, n = 1,579)
- **Booking Behavior:** Mean Lead Time `103.4` days (median `75`), `2.36` nights, Weekend stay `0%`, Special Requests `0%` (avg `0.00`), Guests `1.96`.
- **Dominant Categories:** Segment = `Online TA (51%)`, Meal = `BB (78%)`, Room = `A (74%)`, Customer = `Transient (74%)`.
- **Post-Hoc Outcomes:** Mean ADR `€108.12` (median `€100.00`), Est. Stay Revenue `€254.71`, Cancellation Rate **`45.9%`**.
- **Typical Real Booking (Medoid):** LeadTime=`66d`, Nights=`2`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€79.20`.
- **Recommended Action:** Booked far ahead with zero special requests (~46% cancel rate); apply deposit/reminder nudges & overbooking buffers.

### Cluster 5 — Last-Minute Short Weekday (8.9%, n = 940)
- **Booking Behavior:** Mean Lead Time `3.0` days (median `1`), `1.29` nights, Weekend stay `0%`, Special Requests `20%` (avg `0.28`), Guests `1.72`.
- **Dominant Categories:** Segment = `Online TA (40%)`, Meal = `BB (78%)`, Room = `A (77%)`, Customer = `Transient (86%)`.
- **Post-Hoc Outcomes:** Mean ADR `€102.84` (median `€96.00`), Est. Stay Revenue `€136.85`, Cancellation Rate **`15.2%`**.
- **Typical Real Booking (Medoid):** LeadTime=`1d`, Nights=`1`, Guests=`1`, Segment=`Direct`, Room=`D`, ADR=`€149.00`.
- **Recommended Action:** Likely urgent business/transit stays; very low cancellation risk, keep flexible direct rates.

## Train vs. Validation Share Stability

| Cluster | Persona | train_share_pct | val_share_pct | share_diff_pct | train_LeadTime | val_LeadTime | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Weekday | 19.9 | 19.55 | -0.36 | 74.99 | 73.55 | 118.35 | 116.44 | 21.81 | 21.36 |
| 1 | Last-Minute Weekend Getaways | 10.1 | 10.27 | 0.18 | 15.56 | 16.08 | 108.41 | 109.79 | 17.66 | 18.26 |
| 2 | Engaged Advance Long Weekend | 24.7 | 24.43 | -0.27 | 97.73 | 95.46 | 116.58 | 116.77 | 25.65 | 23.8 |
| 3 | High-Risk Advance Long Weekend | 21.68 | 22.01 | 0.33 | 100.18 | 97.36 | 108.33 | 107.89 | 44.98 | 46.12 |
| 4 | High-Risk Advance Weekday | 14.68 | 14.88 | 0.21 | 104.02 | 103.36 | 107.3 | 108.12 | 46.29 | 45.85 |
| 5 | Last-Minute Short Weekday | 8.94 | 8.86 | -0.08 | 2.98 | 2.99 | 97.57 | 102.84 | 12.35 | 15.21 |