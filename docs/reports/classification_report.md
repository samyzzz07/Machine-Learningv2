# Classification Experiment Report (Generated from Curated JSON Artifacts)

This report consolidates all 40 tracked JSON artifacts under `docs/report/classification/` plus deployment metadata from `outputs/models/classification/individual/manifest.json`.

## 1. Official Production Ensemble — Experiment 10 (`Exp 10 - Enhanced All Five`)

- **Members:** HGB, RF_LDA, NN_PCA_LDA, SVM, LR_LDA
- **Meta-Learner:** `StandardScaler` + `Logistic Regression`
- **Split:** `42,440` grouped training bookings / `10,610` untouched test bookings (`random_state=42`)
- **Selection Policy:** Maximum CV generalization gap `<= 2.0 pp` (relaxed from `1.5 pp` individual limit)
- **Validation ROC-AUC:** `0.881690` (CV gap `1.5599 pp`)
- **Decision Threshold:** `0.5` (uncalibrated risk scores: `probability_calibrated=False`)

### Held-Out Test Performance (`n = 10,610`)

| Metric | Experiment 10 (Ensemble) | Tuned HGB Comparator |
|---|---:|---:|
| **ROC-AUC** | `0.879241` | `0.877040` |
| **PR-AUC** | `0.766804` | `0.762221` |
| **Accuracy** | `79.5947%` | `78.42%` |
| **Precision** | `62.8029%` | `60.62%` |
| **Recall** | `78.8088%` | `80.50%` |
| **F1 Score** | `0.699013` | `0.691600` |

### Meta-Model Weights (Logistic Regression on Standardized Base Scores)

| Base Member | Standardized Weight | Raw Score Weight |
|---|---:|---:|
| `HGB` | `+1.2000` | `+3.8592` |
| `RF_LDA` | `+0.4074` | `+1.3656` |
| `NN_PCA_LDA` | `+0.7315` | `+2.3367` |
| `SVM` | `-0.3616` | `-0.3427` |
| `LR_LDA` | `-0.0865` | `-0.3137` |
| *Intercept* | `-0.5637` | `-3.6586` |

## 2. Constrained Individual Model Tuning (`<= 1.5 pp` Generalization Gap)

| Model Family | Selected Trial | Features | Val ROC-AUC | Train ROC-AUC | Gap (pp) | Val F1 | Val PR-AUC | Optuna Trials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | `#69` | `16` | `0.8803` | `0.8947` | `1.43` | `0.6961` | `0.7680` | `100` |
| **Random Forest** | `#193` | `16` | `0.8736` | `0.8875` | `1.39` | `0.6882` | `0.7525` | `200` |
| **Neural Network (MLP)** | `#139` | `12` | `0.8697` | `0.8843` | `1.46` | `0.6832` | `0.7553` | `241` |
| **Support Vector Machine** | `#31` | `13` | `0.8558` | `0.8691` | `1.33` | `0.6716` | `0.7157` | `50` |
| **Logistic Regression** | `Optuna` | `14` | `0.8231` | `—` | `0.43` | `—` | `—` | `—` |

### Selected Tuned Hyperparameters & Features

- **HGB (16 features):** `{"learning_rate": 0.040560508044367595, "max_iter": 350, "max_leaf_nodes": 15, "max_depth": null, "min_samples_leaf": 80, "l2_regularization": 1.0, "max_bins": 128}`
  - *Unconstrained multi-objective reference (Trial #31):* Val ROC-AUC `0.8845` with `3.28 pp` gap (rejected for exceeding 1.5 pp limit).
- **RF (16 features):** `{"n_estimators": 400, "max_depth": 12, "min_samples_split": 38, "min_samples_leaf": 12, "max_features": 0.25, "criterion": "gini", "bootstrap": true, "max_samples": 0.6}`
- **NN (12 features):** `{"hidden_layers": [256, 128, 64, 32], "dropout": 0.5005575058716043, "weight_decay": 0.038403004190988556, "learning_rate": 0.00025081156860452336, "batch_size": 128, "epochs": 16}`
  - *Single-objective reference (Trial #99):* Val ROC-AUC `0.8744` with `2.73 pp` gap; feature selection baseline (`Experiment 6 - 12 Features`): Val ROC-AUC `0.8664`.
- **SVM (13 features):** `{"kernel": "rbf", "C": 0.6071916324115507, "gamma": "scale"}` (RBF decision score threshold `0.0`; unconstrained Optuna C=3.97 reached `0.8637` ROC-AUC).
- **LR (14 features):** `{"C": 0.4011159336239931, "solver": "liblinear", "penalty": "l2", "l1_ratio": null, "class_weight": "balanced", "max_iter": 2000, "random_state": 42}`

## 3. Dimensionality Reduction Decisions (PCA & Out-of-Fold LDA)

| Classifier | Original CV AUC | Best Low-Gap Representation | Best CV AUC | Gap (pp) | Recommendation |
|---|---:|---|---:|---:|---|
| **HGB Tuned** | `0.8802` | None (Original) | `0.8802` | `1.42` | KEEP ORIGINAL (None) |
| **RF Tuned** | `0.8729` | Join: Orig + OOF-LDA (1) | `0.8753` | `1.80` | KEEP Join: Orig + OOF-LDA (1) (low-gap winner) |
| **LR Tuned** | `0.8231` | Join: Orig + OOF-LDA (1) | `0.8231` | `0.43` | KEEP ORIGINAL (None) |

## 4. Historical & Nested Stacking Reference Studies

- **Nested Stacking Winner (`<= 1.5 pp` strict limit):** `Exp 4 - HGB + RF + NN` — Val ROC-AUC `0.881099`, Gap `1.4351 pp`, Fit time `55.30s`.
- **Earlier Balanced Nested Stack (`best_nested_stacking_summary_both.json`):** CV ROC-AUC `0.8863`, Test ROC-AUC `0.8840`, Gap `7.58 pp` (excluded from final selection due to high gap).
- **Earlier Tuned Stack (`best_stacking_summary_both.json`):** CV ROC-AUC `0.8865`, Test ROC-AUC `0.8854`.
- **Historical Stack Intercept (`meta_model_intercept.json`):** standardized `-0.5540`, raw `-3.1127`.

## 5. Deployed Model Artifacts & Pending CSV Placeholders

- **Installed local `.joblib` models:** `35` individual pipelines + `1` official Experiment 10 stacking ensemble (`outputs/models/classification/`).
- **Pending raw CSV diagnostics (placeholders created under `docs/reports/diagnostics/classification/`):**
  - `threshold_analysis.csv` — threshold operating sweep (F1 / Precision / Recall / Balanced Accuracy).
  - `reliability_table.csv` — calibration reliability bins (predicted vs. observed cancellation rate).
  - `permutation_importance.csv` — feature importance table.
  - `cv_folds.csv` — per-fold cross-validation breakdown.
