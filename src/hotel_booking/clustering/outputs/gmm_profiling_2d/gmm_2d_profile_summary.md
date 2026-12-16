# 2D PCA Gaussian Mixture Model (GMM) — Cluster Profile Report

- **Model:** `GaussianMixture` (`k=5`, `covariance_type='spherical'`, `reg_covar=0.02`, `n_init=5`) trained strictly on the 70% training split in **2D PCA** space.
- **PCA Explained Variance (fit on train only):** `67.57%` (`PC1=42.62%`, `PC2=24.95%`).
- **Validation Metrics (2D PCA, n = 10,610):** Silhouette = **`0.5455`**, Davies-Bouldin = **`0.5768`**, Calinski-Harabasz = **`15542.39`**, 4D-Space Ref. Silhouette = **`0.3363`**.
- **Probabilistic Fit & Certainty:** Avg Log-Likelihood = **`-2.6544`**, Validation BIC = **`56502.2`**, Mean Max Posterior Prob = **`0.9471`**, Borderline (`p < 0.80`) = **`9.74%`**, Mean Entropy = **`0.1344`** nats.
- **Split Stability (TV Drift):** Train vs. Validation = **`0.0050`**, Train vs. Holdout (10%) = **`0.0042`**.
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, `ReservedRoomType`, `CustomerType`, and `DepositType` were **never** used in training; shown strictly post-hoc.

## Booking Personas (2D PCA Space)

### Cluster 0 — Engaged Advance Weekday (23.9% val share / 23.8% GMM weight, n = 2,536)
- **Booking Behavior:** Mean Lead Time `50.8` days (median `22`), `2.00` nights, Weekend stay `17%`, Special Requests `100%` (avg `1.37`), Guests `2.04`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (78%)`, Meal = `BB (73%)`, Room = `A (72%)`, Customer = `Transient (87%)`, Deposit = `No Deposit (100%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9531` (10th pct `0.8207`), Borderline (`p < 0.80`) = `9.3%`, Closest Soft-Overlap Partner = `C3 (Engaged Advance Long Weekend)` (`4.65%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€115.30` (median `€112.00`), Est. Stay Revenue `€233.61`, Cancellation Rate **`18.9%`**.
- **Typical Real Booking (Medoid):** LeadTime=`7d`, Nights=`3`, Guests=`1`, Segment=`Online TA`, Room=`A`, ADR=`€132.33`, Posterior=`0.9999`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty perks.

### Cluster 1 — High-Risk Advance Long Weekend (21.0% val share / 20.9% GMM weight, n = 2,229)
- **Booking Behavior:** Mean Lead Time `101.2` days (median `83`), `4.47` nights, Weekend stay `99%`, Special Requests `0%` (avg `0.00`), Guests `2.05`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (57%)`, Meal = `BB (79%)`, Room = `A (69%)`, Customer = `Transient (83%)`, Deposit = `No Deposit (97%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9646` (10th pct `0.8893`), Borderline (`p < 0.80`) = `6.5%`, Closest Soft-Overlap Partner = `C4 (High-Risk Advance Weekday)` (`3.50%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€108.16` (median `€99.45`), Est. Stay Revenue `€484.29`, Cancellation Rate **`45.9%`**.
- **Typical Real Booking (Medoid):** LeadTime=`74d`, Nights=`4`, Guests=`1`, Segment=`Online TA`, Room=`A`, ADR=`€177.30`, Posterior=`0.9996`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; apply tiered deposits, pre-arrival reminders, and overbooking buffers.

### Cluster 2 — Last-Minute Short Stays (10.2% val share / 10.5% GMM weight, n = 1,079)
- **Booking Behavior:** Mean Lead Time `15.6` days (median `3`), `1.21` nights, Weekend stay `7%`, Special Requests `0%` (avg `0.00`), Guests `1.72`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (40%)`, Meal = `BB (77%)`, Room = `A (77%)`, Customer = `Transient (83%)`, Deposit = `No Deposit (99%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9369` (10th pct `0.7657`), Borderline (`p < 0.80`) = `11.4%`, Closest Soft-Overlap Partner = `C4 (High-Risk Advance Weekday)` (`5.72%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€106.18` (median `€98.00`), Est. Stay Revenue `€129.95`, Cancellation Rate **`23.3%`**.
- **Typical Real Booking (Medoid):** LeadTime=`9d`, Nights=`1`, Guests=`1`, Segment=`Online TA`, Room=`A`, ADR=`€80.00`, Posterior=`0.9979`.
- **Recommended Action:** Urgent/short-notice bookings with low cancellation risk; preserve direct flexible rates and streamlined check-in.

### Cluster 3 — Engaged Advance Long Weekend (26.6% val share / 27.0% GMM weight, n = 2,817)
- **Booking Behavior:** Mean Lead Time `99.0` days (median `75`), `4.27` nights, Weekend stay `94%`, Special Requests `100%` (avg `1.43`), Guests `2.17`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (84%)`, Meal = `BB (76%)`, Room = `A (66%)`, Customer = `Transient (87%)`, Deposit = `No Deposit (100%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9549` (10th pct `0.8354`), Borderline (`p < 0.80`) = `8.4%`, Closest Soft-Overlap Partner = `C0 (Engaged Advance Weekday)` (`4.50%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€116.23` (median `€111.92`), Est. Stay Revenue `€493.42`, Cancellation Rate **`23.6%`**.
- **Typical Real Booking (Medoid):** LeadTime=`51d`, Nights=`4`, Guests=`3`, Segment=`Offline TA/TO`, Room=`A`, ADR=`€68.00`, Posterior=`0.9988`.
- **Recommended Action:** High ADR & strong guest engagement; prioritize special-request fulfillment and loyalty perks.

### Cluster 4 — High-Risk Advance Weekday (18.4% val share / 17.9% GMM weight, n = 1,949)
- **Booking Behavior:** Mean Lead Time `82.5` days (median `54`), `2.45` nights, Weekend stay `33%`, Special Requests `0%` (avg `0.00`), Guests `1.91`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (49%)`, Meal = `BB (78%)`, Room = `A (77%)`, Customer = `Transient (76%)`, Deposit = `No Deposit (95%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9133` (10th pct `0.7098`), Borderline (`p < 0.80`) = `15.0%`, Closest Soft-Overlap Partner = `C2 (Last-Minute Short Stays)` (`4.04%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€106.54` (median `€98.10`), Est. Stay Revenue `€261.70`, Cancellation Rate **`40.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`18d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€79.00`, Posterior=`0.9965`.
- **Recommended Action:** Booked far ahead with few/no requests and elevated cancel rate; apply tiered deposits, pre-arrival reminders, and overbooking buffers.

## Probabilistic Uncertainty & Soft-Boundary Overlap

| Cluster | Persona | gmm_weight_pct | empirical_share_pct | mean_max_prob | borderline_lt80_pct | mean_entropy | top_overlap_cluster | top_overlap_persona | avg_runnerup_prob_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Weekday | 23.78 | 23.9 | 0.9531 | 9.27 | 0.1149 | 3 | Engaged Advance Long Weekend | 4.65 |
| 1 | High-Risk Advance Long Weekend | 20.87 | 21.01 | 0.9646 | 6.55 | 0.0899 | 4 | High-Risk Advance Weekday | 3.5 |
| 2 | Last-Minute Short Stays | 10.48 | 10.17 | 0.9369 | 11.4 | 0.1612 | 4 | High-Risk Advance Weekday | 5.72 |
| 3 | Engaged Advance Long Weekend | 27.01 | 26.55 | 0.9549 | 8.41 | 0.1069 | 0 | Engaged Advance Weekday | 4.5 |
| 4 | High-Risk Advance Weekday | 17.86 | 18.37 | 0.9133 | 14.98 | 0.2357 | 2 | Last-Minute Short Stays | 4.04 |

## Train vs. Validation vs. Holdout Stability

| Cluster | Persona | train_share_pct | val_share_pct | holdout_share_pct | val_minus_train_pct | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc | holdout_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Engaged Advance Weekday | 23.77 | 23.9 | 23.75 | 0.13 | 116.37 | 115.3 | 18.61 | 18.85 | 18.02 |
| 1 | High-Risk Advance Long Weekend | 20.89 | 21.01 | 20.87 | 0.12 | 108.41 | 108.16 | 45.37 | 45.85 | 44.99 |
| 2 | Last-Minute Short Stays | 10.36 | 10.17 | 10.54 | -0.19 | 101.02 | 106.18 | 20.35 | 23.26 | 20.21 |
| 3 | Engaged Advance Long Weekend | 26.86 | 26.55 | 27.11 | -0.31 | 116.47 | 116.23 | 25.52 | 23.57 | 24.06 |
| 4 | High-Risk Advance Weekday | 18.12 | 18.37 | 17.74 | 0.25 | 105.94 | 106.54 | 39.98 | 40.43 | 40.91 |