# Classification Report Materials

This directory contains curated experimental evidence for the
hotel booking cancellation classification task.

## Results inventory

| Category | CSV | PNG | JSON | Total |
|---|---:|---:|---:|---:|
| baseline_vs_tuned | 3 | 10 | 0 | 13 |
| dimensionality_reduction | 11 | 4 | 2 | 17 |
| final_model | 3 | 4 | 1 | 8 |
| hgb | 15 | 11 | 9 | 35 |
| lr | 5 | 6 | 2 | 13 |
| nn | 21 | 37 | 9 | 67 |
| rf | 8 | 6 | 6 | 20 |
| stacking | 19 | 13 | 4 | 36 |
| svm | 13 | 5 | 7 | 25 |
| Total | 98 | 96 | 40 | 234 |

## Baseline and tuned classifiers

Five classifier families are implemented and evaluated:

- Histogram Gradient Boosting
- Random Forest
- Logistic Regression
- Support Vector Machine
- Neural Network

The baseline_vs_tuned directory contains the unified comparison
of their baseline and tuned configurations.

## Dimensionality reduction

The dimensionality_reduction directory preserves numerical PCA,
full-matrix PCA, LDA and joined feature augmentation experiments.

The selected standalone representations include:

- HGB: original selected features.
- RF: original features plus group-aware OOF-LDA.
- LR: original selected features.
- NN: original features plus PCA and group-aware OOF-LDA.

The enhanced LR representation is also evaluated within stacking.

## Stacking experiments

The stacking directory preserves historical and enhanced
stacking experiments, including all ten configurations.

The initial selection used a maximum validation ROC-AUC
generalization gap of 1.5 percentage points.

The enhanced experiments used a relaxed limit of 2.0
percentage points.

Experiment 4 was the original selected ensemble.
Experiment 10 achieved the highest validation ROC-AUC
under the enhanced selection policy.

Under a strict 1.5 percentage-point limit across all ten
experiments, Experiment 9 would be preferred.

## Final classification model

Experiment 10 - Enhanced All Five

Members:

- HGB Tuned
- RF + Original and OOF-LDA
- NN + Original, PCA and OOF-LDA
- SVM Tuned
- LR + Original and OOF-LDA

Validation ROC-AUC: 0.881690
Validation ROC-AUC gap: 1.5599 percentage points.

Test accuracy: 0.795947
Test precision: 0.628029
Test recall: 0.788088
Test F1: 0.699013
Test ROC-AUC: 0.879241
Test PR-AUC: 0.766804

The final_model directory contains the official Experiment 10
evaluation and its comparison against HGB Tuned.

The ensemble improves several predictive metrics, but HGB
remains considerably faster and has higher test recall.

## Historical evidence

Earlier stacking evaluations are retained separately under
stacking/final_model_evaluation.

They must not be confused with the official Experiment 10
evaluation under final_model.

## Trained model artifacts

The deployment collection contains 35 individual fitted
pipelines and one final stacking ensemble.

All 36 models successfully completed a local 10-row
prediction smoke test without retraining.

The trained binaries are stored locally and excluded from
the current Git-tracked source tree.

Original Optuna databases and per-booking prediction files
are preserved outside this curated report directory.

Smoke-test metrics are not independent test-set performance
estimates.

## Contributions

The collected results consolidate the experimental work
performed by Aly and Salma.

Original experimental outputs remain preserved separately.
