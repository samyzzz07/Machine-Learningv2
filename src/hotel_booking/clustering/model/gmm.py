"""Gaussian Mixture Model experimentation on preprocessed clustering features."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from hotel_booking.clustering.config import GMM_REG_COVAR, K_RANGE, SEED
from hotel_booking.clustering.preprocessing.data_loader import as_dense_float


def _validate_features(X):
    X_arr = as_dense_float(X)
    if X_arr.ndim != 2 or not np.isfinite(X_arr).all():
        raise ValueError("X must be a finite 2D numeric matrix.")
    return X_arr


def run_gmm_experiments(
    X,
    *,
    X_val=None,
    components=K_RANGE,
    covariance_types=("full", "tied", "diag", "spherical"),
    reg_covar=GMM_REG_COVAR,
    random_state=SEED,
):
    X_train = _validate_features(X)
    X_eval = X_train if X_val is None else _validate_features(X_val)

    results = []
    best_model = None
    best_bic = float("inf")
    best_k = None
    best_covariance = None

    for covariance in covariance_types:
        for k in components:
            try:
                model = GaussianMixture(
                    n_components=k,
                    covariance_type=covariance,
                    n_init=3,
                    reg_covar=reg_covar,
                    random_state=random_state,
                )

                model.fit(X_train)
                eval_labels = model.predict(X_eval)

                # Skip invalid clustering results
                n_unique = len(np.unique(eval_labels))
                if n_unique < 2 or n_unique >= len(X_eval):
                    continue

                # Evaluation metrics on the preprocessed matrix
                silhouette = silhouette_score(
                    X_eval,
                    eval_labels,
                    sample_size=min(2000, len(X_eval)),
                    random_state=random_state,
                )

                db = davies_bouldin_score(X_eval, eval_labels)
                ch = calinski_harabasz_score(X_eval, eval_labels)

                aic = model.aic(X_train)
                bic = model.bic(X_train)

                row = {
                    "n_components": k,
                    "covariance_type": covariance,
                    "silhouette": silhouette,
                    "davies_bouldin": db,
                    "calinski_harabasz": ch,
                    "AIC": aic,
                    "BIC": bic,
                }
                if X_val is not None:
                    row["val_log_likelihood"] = float(model.score(X_eval))

                results.append(row)

                # Select the model with the lowest BIC
                if bic < best_bic:
                    best_bic = bic
                    best_model = model
                    best_k = k
                    best_covariance = covariance

                print(f"GMM: K={k}, covariance={covariance}, BIC={bic:.2f}")

            except Exception as e:
                print(f"Skipped K={k}, {covariance}: {e}")

    if best_model is None:
        raise ValueError("No valid GMM model was found.")

    results_df = pd.DataFrame(results)

    return best_model, results_df, best_k, best_covariance
