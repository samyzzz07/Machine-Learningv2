# Classification experiment methodology

## Data preparation and leakage

The target is `IsCanceled`. The intended deployment is booking creation. Exclude `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList` and `RequiredCarParkingSpaces` from the final representation. The extended representation retains `ADR`, `DepositType` and `TotalOfSpecialRequests`; their booking-time availability is assumed, not established by timestamped snapshots. Retrospective performance therefore does not establish leakage-free prospective deployment. Confirm these fields with the source system before operational use.

Missing Children and Agent are filled with 0 and Country with Unknown. Six deterministic engineered features are `has_agent`, `total_guests`, `total_nights`, `has_children`, `is_prev_canceller`, and `arrival_days` (days since 2015-01-01). Encoders, scaling and learned dimensionality reductions belong inside fitted training pipelines. The baseline feature set defines duplicate groups; the split uses the first fold of five-fold shuffled StratifiedGroupKFold, seed 42. The final pipeline checks zero overlapping train/test groups. Duplicate bookings are not indiscriminately dropped.

## Individual models

The workflow includes baseline evaluation, permutation feature importance, feature selection, single-objective tuning, constrained tuning and baseline/tuned comparison. The unified comparison evaluates ten configurations with grouped cross-validation. The final individual tuning acceptance criterion was an absolute mean train-validation ROC-AUC difference no greater than 1.5 percentage points. Within an eligible comparison, prefer the highest mean validation ROC-AUC, with smaller gap as a tie-breaker. Historical studies may use different criteria; preserve their original outputs rather than rewriting their history. Individual LR experiment tables are available under docs/report/classification/lr/.

## PCA and LDA

Numeric PCA explained variance and PCA/LDA comparisons are implemented in `pca_lda_experiments.py`, `main_For_All.py` and `experiments/run_remaining_pca_lda.py`. PCA is unsupervised; LDA uses training labels. Out-of-fold LDA generates group-aware training representations without using the row's own fold labels and fits a full training transform for later inference. The collected explained-variance tables, PCA/LDA comparisons and representation selection decisions are available under docs/report/classification/dimensionality_reduction/.

## Stacking and selection

Nested stacking uses group-aware outer and inner folds. Base-model out-of-fold scores are used for meta-model fitting; the final pipeline refits base models on the training set. SVM supplies decision scores rather than probabilities. The other members provide positive-class probabilities. The meta-model standardizes these inputs and applies logistic regression. The ensemble acceptance limit was relaxed to 2.0 percentage points from the individual-model limit of 1.5; disclose this change when comparing results. The selected model is Experiment 10. Test metrics are reported for evaluation, not the selection criterion. All ten stacking configurations are documented under docs/report/classification/stacking/. Experiment 4 was selected under the initial 1.5 percentage-point limit. Experiment 10 was selected under the relaxed 2.0 percentage-point limit. Under a strict 1.5 percentage-point limit across all ten configurations, Experiment 9 would be preferred. The recorded metrics have been reviewed without rerunning the historical experiments.

| CV reference | Tuned HGB | Experiment 10 |
|---|---:|---:|
| Mean validation ROC-AUC | 0.880325 | 0.881690 |
| Absolute generalization gap (pp) | 1.4327 | 1.5599 |

These are previous-CV reference values embedded in `main_pipeline.py`, not a newly computed CV run during final fitting. Retain the original nested/enhanced result tables as evidence.

## Final evaluation

The final model and tuned HGB comparator were evaluated on 10,610 test bookings. See `../report/classification/final_model/final_model_comparison.csv` for full metrics and `fit_times.csv` for fitting details. The final comparison reports 79.59% vs 78.42% accuracy, 0.879241 vs 0.877040 ROC-AUC and 0.766804 vs 0.762221 PR-AUC (ensemble vs HGB). The ensemble trades reduced recall for improved precision and overall accuracy. The report also includes confusion matrices, ROC and precision-recall curves, and meta-model coefficients. Scores are uncalibrated and timing is hardware-dependent.

Historical experiments and databases are kept at their original result paths; no studies were rerun during organization. The earlier Experiment 4 artifact is backed up separately.
