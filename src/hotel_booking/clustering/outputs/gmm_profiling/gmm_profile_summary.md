# Optuna-Tuned Gaussian Mixture Model (GMM) — Cluster Profile Report

- **Saved Artifact:** `gmm_optuna_model.pkl` *(loaded directly, zero retraining)*
- **Model Hyperparameters:** `{'n_components': 8, 'covariance_type': 'tied', 'reg_covar': 0.0599748244824311, 'init_params': 'kmeans', 'n_init': 7, 'max_iter': 300, 'tol': 0.009180392396243962}`
- **Clustering Features:** `['LeadTime', 'TotalNights', 'HasWeekend', 'HasSpecialReq']` (space: `raw`)
- **Validation Set Metrics (n = 10,610):** Silhouette = **`0.4190`**, Davies-Bouldin = **`0.8999`**, Calinski-Harabasz = **`4843.03`**, Avg Log-Likelihood = **`-2.9430`**, Validation BIC = **`62905.5`**.
- **Probabilistic Certainty:** Mean Max Posterior Probability = **`0.9159`**, Borderline Bookings (`p < 0.80`) = **`16.49%`**, Mean Assignment Entropy = **`0.2017`** nats.
- **Split Stability (TV Drift):** Train vs. Validation = **`0.0104`**, Train vs. Holdout (10%) = **`0.0062`** *(0 = identical cluster proportions)*.
- **Leakage Control:** `ADR`, `IsCanceled`, `MarketSegment`, `Meal`, `ReservedRoomType`, `CustomerType`, and `DepositType` were **never** used during clustering; they are reported strictly post-hoc for business interpretation.

## Booking Personas

### Cluster 0 — High-Risk Advance Long Weekend (23.1% val share / 22.1% GMM weight, n = 2,455)
- **Booking Behavior:** Mean Lead Time `96.0` days (median `77`), `4.14` nights, Weekend stay `100%`, Special Requests `0%` (avg `0.00`), Guests `2.03`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (57%)`, Meal = `BB (79%)`, Room = `A (70%)`, Customer = `Transient (83%)`, Deposit = `No Deposit (97%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9573` (10th pct `0.8500`), Borderline (`p < 0.80`) = `7.5%`, Closest Soft-Overlap Partner = `C7 (Unengaged Last-Minute Weekend)` (`4.27%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€108.33` (median `€99.30`), Est. Stay Revenue `€449.24`, Cancellation Rate **`46.1%`**.
- **Typical Real Booking (Medoid):** LeadTime=`70d`, Nights=`4`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€74.80`, Posterior=`0.9957`.
- **Recommended Action:** Booked ~3+ months ahead with zero special requests (~46% cancel rate); enforce tiered deposit rules, pre-arrival reconfirmation nudges, and overbooking buffers.

### Cluster 1 — Engaged Last-Minute Weekday (6.6% val share / 6.9% GMM weight, n = 702)
- **Booking Behavior:** Mean Lead Time `4.8` days (median `3`), `1.52` nights, Weekend stay `0%`, Special Requests `100%` (avg `1.35`), Guests `1.92`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (67%)`, Meal = `BB (77%)`, Room = `A (74%)`, Customer = `Transient (88%)`, Deposit = `No Deposit (100%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.8752` (10th pct `0.6389`), Borderline (`p < 0.80`) = `26.1%`, Closest Soft-Overlap Partner = `C5 (Engaged Advance Weekday)` (`12.48%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€109.43` (median `€109.00`), Est. Stay Revenue `€175.62`, Cancellation Rate **`10.3%`**.
- **Typical Real Booking (Medoid):** LeadTime=`4d`, Nights=`2`, Guests=`3`, Segment=`Online TA`, Room=`D`, ADR=`€175.00`, Posterior=`0.8952`.
- **Recommended Action:** Lowest cancellation risk (~10%); short business/city trips with explicit needs—use express check-in and corporate/repeat-guest loyalty perks.

### Cluster 2 — Engaged Last-Minute Weekend (6.2% val share / 7.6% GMM weight, n = 659)
- **Booking Behavior:** Mean Lead Time `9.8` days (median `7`), `2.52` nights, Weekend stay `100%`, Special Requests `100%` (avg `1.40`), Guests `1.99`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (78%)`, Meal = `BB (73%)`, Room = `A (74%)`, Customer = `Transient (89%)`, Deposit = `No Deposit (100%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.8038` (10th pct `0.5670`), Borderline (`p < 0.80`) = `45.5%`, Closest Soft-Overlap Partner = `C6 (Engaged Advance Long Weekend)` (`19.62%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€117.51` (median `€115.00`), Est. Stay Revenue `€295.88`, Cancellation Rate **`13.5%`**.
- **Typical Real Booking (Medoid):** LeadTime=`11d`, Nights=`3`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€87.00`, Posterior=`0.6545`.
- **Recommended Action:** High-ADR, low-cancel short-notice leisure stays; prioritize room upgrades, late-checkout upsells, and fast request fulfillment.

### Cluster 3 — Unengaged Last-Minute Weekday (6.7% val share / 7.1% GMM weight, n = 708)
- **Booking Behavior:** Mean Lead Time `2.8` days (median `1`), `1.40` nights, Weekend stay `0%`, Special Requests `0%` (avg `0.00`), Guests `1.65`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (36%)`, Meal = `BB (79%)`, Room = `A (78%)`, Customer = `Transient (85%)`, Deposit = `No Deposit (99%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9166` (10th pct `0.6841`), Borderline (`p < 0.80`) = `17.7%`, Closest Soft-Overlap Partner = `C4 (High-Risk Advance Weekday)` (`8.34%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€104.23` (median `€95.00`), Est. Stay Revenue `€147.30`, Cancellation Rate **`16.0%`**.
- **Typical Real Booking (Medoid):** LeadTime=`2d`, Nights=`1`, Guests=`2`, Segment=`Corporate`, Room=`A`, ADR=`€75.00`, Posterior=`0.9877`.
- **Recommended Action:** Very short solo/transit weekday stays booked ~3 days ahead; keep flexible direct rates and streamlined self-check-in.

### Cluster 4 — High-Risk Advance Weekday (15.3% val share / 14.8% GMM weight, n = 1,619)
- **Booking Behavior:** Mean Lead Time `101.3` days (median `73`), `2.32` nights, Weekend stay `0%`, Special Requests `0%` (avg `0.00`), Guests `1.97`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (51%)`, Meal = `BB (78%)`, Room = `A (74%)`, Customer = `Transient (74%)`, Deposit = `No Deposit (94%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9523` (10th pct `0.8238`), Borderline (`p < 0.80`) = `8.9%`, Closest Soft-Overlap Partner = `C3 (Unengaged Last-Minute Weekday)` (`4.77%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€108.21` (median `€100.00`), Est. Stay Revenue `€250.50`, Cancellation Rate **`45.5%`**.
- **Typical Real Booking (Medoid):** LeadTime=`67d`, Nights=`2`, Guests=`3`, Segment=`Offline TA/TO`, Room=`A`, ADR=`€105.00`, Posterior=`0.9951`.
- **Recommended Action:** Booked ~3+ months ahead with zero special requests (~46% cancel rate); enforce tiered deposit rules, pre-arrival reconfirmation nudges, and overbooking buffers.

### Cluster 5 — Engaged Advance Weekday (14.7% val share / 14.7% GMM weight, n = 1,564)
- **Booking Behavior:** Mean Lead Time `95.5` days (median `69`), `2.53` nights, Weekend stay `0%`, Special Requests `100%` (avg `1.38`), Guests `2.13`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (84%)`, Meal = `BB (73%)`, Room = `A (70%)`, Customer = `Transient (85%)`, Deposit = `No Deposit (100%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.9173` (10th pct `0.7025`), Borderline (`p < 0.80`) = `16.2%`, Closest Soft-Overlap Partner = `C1 (Engaged Last-Minute Weekday)` (`8.27%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€117.06` (median `€112.50`), Est. Stay Revenue `€293.30`, Cancellation Rate **`24.8%`**.
- **Typical Real Booking (Medoid):** LeadTime=`67d`, Nights=`2`, Guests=`3`, Segment=`Online TA`, Room=`D`, ADR=`€142.20`, Posterior=`0.9765`.
- **Recommended Action:** High ADR & strong guest commitment (~24-25% cancel vs ~46% unengaged); protect revenue via pre-arrival request confirmation and targeted upsells.

### Cluster 6 — Engaged Advance Long Weekend (22.9% val share / 21.5% GMM weight, n = 2,428)
- **Booking Behavior:** Mean Lead Time `102.4` days (median `81`), `4.29` nights, Weekend stay `100%`, Special Requests `100%` (avg `1.42`), Guests `2.19`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (85%)`, Meal = `BB (76%)`, Room = `A (65%)`, Customer = `Transient (87%)`, Deposit = `No Deposit (100%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.8977` (10th pct `0.6945`), Borderline (`p < 0.80`) = `18.1%`, Closest Soft-Overlap Partner = `C2 (Engaged Last-Minute Weekend)` (`10.23%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€116.35` (median `€112.04`), Est. Stay Revenue `€496.46`, Cancellation Rate **`24.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`78d`, Nights=`4`, Guests=`2`, Segment=`Offline TA/TO`, Room=`A`, ADR=`€60.00`, Posterior=`0.9563`.
- **Recommended Action:** High ADR & strong guest commitment (~24-25% cancel vs ~46% unengaged); protect revenue via pre-arrival request confirmation and targeted upsells.

### Cluster 7 — Unengaged Last-Minute Weekend (4.5% val share / 5.3% GMM weight, n = 475)
- **Booking Behavior:** Mean Lead Time `3.6` days (median `3`), `2.42` nights, Weekend stay `100%`, Special Requests `0%` (avg `0.00`), Guests `1.67`.
- **Dominant Categories (post-hoc):** Segment = `Online TA (38%)`, Meal = `BB (77%)`, Room = `A (83%)`, Customer = `Transient (85%)`, Deposit = `No Deposit (99%)`.
- **GMM Probabilistic Fit:** Mean Max Posterior = `0.8817` (10th pct `0.6188`), Borderline (`p < 0.80`) = `25.7%`, Closest Soft-Overlap Partner = `C0 (High-Risk Advance Long Weekend)` (`11.83%` mean runner-up prob).
- **Post-Hoc Outcomes:** Mean ADR `€101.84` (median `€95.00`), Est. Stay Revenue `€246.35`, Cancellation Rate **`16.4%`**.
- **Typical Real Booking (Medoid):** LeadTime=`4d`, Nights=`2`, Guests=`2`, Segment=`Online TA`, Room=`A`, ADR=`€155.00`, Posterior=`0.9211`.
- **Recommended Action:** Price-sensitive spontaneous weekend stays with low cancel risk; convert with targeted mobile direct offers and breakfast/parking add-ons.

## Probabilistic Uncertainty & Soft-Boundary Overlap

| Cluster | Persona | gmm_weight_pct | empirical_share_pct | mean_max_prob | borderline_lt80_pct | mean_entropy | top_overlap_cluster | top_overlap_persona | avg_runnerup_prob_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | High-Risk Advance Long Weekend | 22.12 | 23.14 | 0.9573 | 7.45 | 0.1147 | 7 | Unengaged Last-Minute Weekend | 4.27 |
| 1 | Engaged Last-Minute Weekday | 6.88 | 6.62 | 0.8752 | 26.07 | 0.2797 | 5 | Engaged Advance Weekday | 12.48 |
| 2 | Engaged Last-Minute Weekend | 7.57 | 6.21 | 0.8038 | 45.52 | 0.4103 | 6 | Engaged Advance Long Weekend | 19.62 |
| 3 | Unengaged Last-Minute Weekday | 7.14 | 6.67 | 0.9166 | 17.66 | 0.191 | 4 | High-Risk Advance Weekday | 8.34 |
| 4 | High-Risk Advance Weekday | 14.81 | 15.26 | 0.9523 | 8.89 | 0.1198 | 3 | Unengaged Last-Minute Weekday | 4.77 |
| 5 | Engaged Advance Weekday | 14.7 | 14.74 | 0.9173 | 16.18 | 0.1978 | 1 | Engaged Last-Minute Weekday | 8.27 |
| 6 | Engaged Advance Long Weekend | 21.49 | 22.88 | 0.8977 | 18.12 | 0.2587 | 2 | Engaged Last-Minute Weekend | 10.23 |
| 7 | Unengaged Last-Minute Weekend | 5.3 | 4.48 | 0.8817 | 25.68 | 0.2637 | 0 | High-Risk Advance Long Weekend | 11.83 |

## Train vs. Validation vs. Holdout Stability

| Cluster | Persona | train_share_pct | val_share_pct | holdout_share_pct | val_minus_train_pct | train_ADR_posthoc | val_ADR_posthoc | train_CancelPct_posthoc | val_CancelPct_posthoc | holdout_CancelPct_posthoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | High-Risk Advance Long Weekend | 22.92 | 23.14 | 22.92 | 0.22 | 108.72 | 108.33 | 45.17 | 46.15 | 44.65 |
| 1 | Engaged Last-Minute Weekday | 6.23 | 6.62 | 6.39 | 0.38 | 110.22 | 109.43 | 9.11 | 10.26 | 9.44 |
| 2 | Engaged Last-Minute Weekend | 5.96 | 6.21 | 5.71 | 0.25 | 117.37 | 117.51 | 11.75 | 13.51 | 11.88 |
| 3 | Unengaged Last-Minute Weekday | 6.88 | 6.67 | 7.03 | -0.2 | 98.02 | 104.23 | 13.51 | 15.96 | 12.06 |
| 4 | High-Risk Advance Weekday | 15.07 | 15.26 | 14.74 | 0.19 | 107.05 | 108.21 | 45.7 | 45.52 | 46.93 |
| 5 | Engaged Advance Weekday | 15.34 | 14.74 | 15.49 | -0.6 | 119.17 | 117.06 | 25.12 | 24.81 | 23.97 |
| 6 | Engaged Advance Long Weekend | 23.1 | 22.88 | 23.26 | -0.22 | 116.03 | 116.35 | 26.66 | 24.42 | 24.96 |
| 7 | Unengaged Last-Minute Weekend | 4.5 | 4.48 | 4.45 | -0.02 | 100.33 | 101.84 | 14.61 | 16.42 | 17.37 |