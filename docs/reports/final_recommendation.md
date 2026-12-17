# Final Model Recommendations — City Hotel Booking ML

## 1. Regression (`ADR` Nightly Rate Forecast)
- **Recommended Champion:** **V2 Top-3 Equal-Weight Ensemble (`1/3 HGBR + 1/3 CatBoost + 1/3 LightGBM`) + Hybrid Zero-ADR Rule**
- **Performance:** 5-Fold CV RMSE **`13.9094 ± 0.3052`**, Held-Out Paid Test RMSE **`13.6361`** (MAE `8.23`, R² `0.8775`, gap `12.58%`), All-Bookings Test RMSE **`14.6635`** (saving `-3.6544` RMSE via the deterministic zero-ADR rule).
- **Local Serving Status:** Placeholder demo rules active in Live Inference until fitted regression `.joblib`/`.pkl` binaries are placed in `outputs/models/regression/`.

## 2. Classification (`IsCanceled` Cancellation Risk)
- **Recommended Champion:** **Experiment 10 — Enhanced All Five** (`HGB + RF_LDA + NN_PCA_LDA + SVM + LR_LDA`)
- **Performance:** Validation ROC-AUC **`0.881690`** (gap `1.56 pp`), Untouched Test ROC-AUC **`0.879241`**, PR-AUC **`0.766804`**, F1 **`0.6990`**, Accuracy **`79.59%`**.
- **Fast / PyTorch-Free Alternative:** **HGB (Tuned)** achieves **`0.877040`** Test ROC-AUC with `80.50%` recall and millisecond latency without requiring PyTorch.
- **Local Serving Status:** All **36** fitted `.joblib` models installed in `outputs/models/classification/`.

## 3. Clustering (Booking Persona Segmentation)
- **Recommended Champions:** **GMM (Optuna 4D)** (Silhouette **`0.4190`**, Davies–Bouldin **`0.8999`**, soft segment probabilities) and **K-Means (Optuna 4D)** (Silhouette **`0.4175`**, 6 balanced segments), complemented by **HDBSCAN (Continuous FAMD)** (`96.51%` depth-3 decision-tree fidelity).
- **Local Serving Status:** All **15** `.pkl` artifacts consolidated in `outputs/models/clustering/` (13 directly callable in Live Inference).
