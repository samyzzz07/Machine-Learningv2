
import numpy as np
import pandas as pd

from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.preprocessing import StandardScaler


def run_gmm_experiments(
    X,
    components=range(2, 16),
    covariance_types=("full", "tied", "diag", "spherical"),
    random_state=42
):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    results = []
    best_model = None
    best_bic = float("inf")

    for covariance in covariance_types:
        for k in components:

            try:
                model = GaussianMixture(
                    n_components=k,
                    covariance_type=covariance,
                    n_init=3,
                    reg_covar=1e-6,
                    random_state=random_state
                )

                model.fit(X_scaled)
                labels = model.predict(X_scaled)

                # Skip invalid clustering results
                if len(np.unique(labels)) < 2:
                    continue

                if len(np.unique(labels)) >= len(X_scaled):
                    continue

                # Evaluation metrics
                silhouette = silhouette_score(
                    X_scaled,
                    labels,
                    sample_size=min(2000, len(X_scaled)),
                    random_state=random_state
                )

                db = davies_bouldin_score(X_scaled, labels)
                ch = calinski_harabasz_score(X_scaled, labels)

                aic = model.aic(X_scaled)
                bic = model.bic(X_scaled)

                results.append({
                    "n_components": k,
                    "covariance_type": covariance,
                    "silhouette": silhouette,
                    "davies_bouldin": db,
                    "calinski_harabasz": ch,
                    "AIC": aic,
                    "BIC": bic
                })

                # Select the model with the lowest BIC
                if bic < best_bic:
                    best_bic = bic
                    best_model = model
                    best_k = k
                    best_covariance = covariance

                print(
                    f"GMM: K={k}, covariance={covariance}, "
                    f"BIC={bic:.2f}"
                )

            except Exception as e:
                print(f"Skipped K={k}, {covariance}: {e}")

    if best_model is None:
        raise ValueError("No valid GMM model was found.")

    results_df = pd.DataFrame(results)

    return (
        scaler,
        best_model,
        results_df,
        best_k,
        best_covariance
    )
