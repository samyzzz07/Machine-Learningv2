
from pathlib import Path
import joblib
import pandas as pd


from hotel_booking.clustering.model.gmm import run_gmm_experiments

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "gmm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train_gmm(X, feature_names=None):

    (
        scaler,
        best_model,
        results,
        best_k,
        best_covariance
    ) = run_gmm_experiments(X)

    # Save the experiment results
    results.to_csv(
        OUTPUT_DIR / "gmm_results.csv",
        index=False
    )

    # Save the trained model and scaler together
    model_data = {
        "scaler": scaler,
        "model": best_model,
        "feature_names": feature_names,
        "n_components": best_k,
        "covariance_type": best_covariance
    }

    joblib.dump(
        model_data,
        OUTPUT_DIR / "best_gmm_model.pkl"
    )

    # Generate cluster labels and probabilities
    X_scaled = scaler.transform(X)

    labels = best_model.predict(X_scaled)
    probabilities = best_model.predict_proba(X_scaled)

    output = pd.DataFrame({
        "Cluster": labels
    })

    for i in range(best_k):
        output[f"Cluster_{i}_Probability"] = probabilities[:, i]

    output.to_csv(
        OUTPUT_DIR / "gmm_clustered.csv",
        index=False
    )

    print("\nBest GMM model saved!")
    print("Best number of components:", best_k)
    print("Best covariance type:", best_covariance)
    print("Best BIC:", best_model.bic(X_scaled))

    return model_data, results, output
