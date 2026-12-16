# Hotel booking cancellation classification

## Objective and data

Predict `IsCanceled` for City Hotel (H2) bookings: 0 = not canceled, 1 = canceled. The intended prediction point is booking creation, conditional on feature availability at that point. The cleaned dataset has 53,050 bookings (37,097 not canceled; 15,953 canceled). The grouped split uses 42,440 training and 10,610 test records, random state 42. The original representation has 22 predictors; the extended representation has 25. Identical baseline feature records are grouped so they do not cross the training/test boundary.

## Model configurations

| Family | Baseline | Tuned | Selected features |
|---|---|---|---:|
| HGB | Yes | Yes | 16 |
| Random Forest | Yes | Yes | 16 |
| Logistic Regression | Yes | Yes | 14 |
| SVM | Yes | Yes | 13 |
| Neural network | Yes | Yes | 12 |

`model_registry.py` exposes the ten unfitted configurations. The deployment collection contains 35 individual fitted pipelines covering baseline, tuned, PCA, LDA and combined representations, plus the official Experiment 10 stacking ensemble.

## Final ensemble

Experiment 10 - Enhanced All Five combines HGB, RF with original features plus out-of-fold LDA, NN with original features plus PCA and out-of-fold LDA, SVM, and LR with original features plus out-of-fold LDA. The standardized base scores feed a logistic regression meta-model trained on out-of-fold predictions. The decision threshold is 0.5. Scores are not independently calibrated probabilities.

| Test metric | Tuned HGB | Experiment 10 |
|---|---:|---:|
| Accuracy | 78.42% | 79.59% |
| Precision | 60.62% | 62.80% |
| Recall | 80.50% | 78.81% |
| F1 | 69.16% | 69.90% |
| ROC-AUC | 0.877040 | 0.879241 |
| PR-AUC | 0.762221 | 0.766804 |

The ensemble improves most reported metrics but reduces recall and increases computation. See the report CSV for full precision.

## Source organization

All files below are relative to `src/hotel_booking/classification/`.

| Component | Files |
|---|---|
| Data | `preprocessing.py`, `data_split.py`, `feature_transformer.py` |
| Models | `models.py`, `model_registry.py`, `hgb_tuned.py`, `rf_tuned.py`, `lr_tuned.py`, `svm_tuned.py`, `nn_model.py`, `nn_tuned.py`, `nn_final.py` |
| Evaluation | `evaluate.py`, `feature_importance.py`, `feature_selection.py`, `overfitting_analysis.py` |
| Tuning | `*_tuning_pipeline.py`, `multiobjective_tuning.py`, `nn_multiobjective_tuning.py`, `svm_parallel_tuning.py` |
| Reduction and stacking | `pca_lda_experiments.py`, `main_For_All.py`, `nested_stacking_experiments.py`, `enhanced_stacking_experiments.py`, `stacking_pipeline.py` |
| Official training | `main_pipeline.py` |
| Model export | `export_models.py` |
| Inference | `predict.py`, `predict_any.py` |
| Historical experiments | `experiments/` (19 relocated scripts) |

Shared modules and model class paths are retained for saved-model and study compatibility. Historical Experiment 4 training now writes to `artifacts/classification_exp4/`, not the official model location.

## Usage

From the repository root, install a compatible environment (see [ENVIRONMENT.md](ENVIRONMENT.md)) and install the local package:

```powershell
python -m pip install -e .
python -m hotel_booking.classification.model_registry
```

For inference, place the trusted Experiment 10 joblib and matching metadata in `outputs/models/classification/`:

```powershell
python -m hotel_booking.classification.predict --input data/processed/H2_cleaned.csv --output outputs/results/predictions.csv --limit 10
```

To retrain only when intentionally required:

```powershell
python -m hotel_booking.classification.main_pipeline
```

**Warning:** training replaces the official saved model. Normal inference does not train. The saved model should be transferred separately when excluded from submission or Git tracking. Do not assume an older tracked artifact is Experiment 10.

## Verification and remaining work

Local checks passed: 50 module imports, ten model configurations, saved artifact loading, prediction consistency before/after refactoring, single and batch input, missing/empty input, and inference with CUDA disabled. This is not a full run of every training script or a test of the actual frontend on another machine.

Original results remain in `outputs/results/`. Curated results are in `docs/report/classification/`. All collected LR, PCA/LDA and stacking results have been organized. The curated report contains 234 experimental evidence files. All 36 deployed models successfully passed local 10-row inference smoke tests without retraining.

- [Experiment methodology](EXPERIMENTS.md)
- [Frontend integration](FRONTEND_INTEGRATION.md)
- [Environment](ENVIRONMENT.md)
- [Report materials](../report/classification/README.md)
- [Shared leakage audit](../leakage_audit.md)
