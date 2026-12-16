"""Train and persist the best GMM model using preprocessed clustering features."""

from pathlib import Path

import joblib
import pandas as pd

from hotel_booking.clustering.config import K_RANGE, SEED, USE_ADR
from hotel_booking.clustering.model.gmm import run_gmm_experiments
from hotel_booking.clustering.preprocessing.data_loader import as_dense_float

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "gmm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train_gmm(
    X,
    feature_names=None,
    preprocessor=None,
    *,
    X_val=None,
    X_full=None,
    use_adr=USE_ADR,
    adr_cap=None,
    components=K_RANGE,
    covariance_types=("full", "tied", "diag", "spherical"),
    random_state=SEED,
    output_dir=OUTPUT_DIR,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train = as_dense_float(X)
    X_val_arr = None if X_val is None else as_dense_float(X_val)
    X_predict = X_train if X_full is None else as_dense_float(X_full)

    best_model, results, best_k, best_covariance = run_gmm_experiments(
        X_train,
        X_val=X_val_arr,
        components=components,
        covariance_types=covariance_types,
        random_state=random_state,
    )

    # Save the experiment results
    results.to_csv(output_dir / "gmm_results.csv", index=False)

    # Save the trained model and data_loader preprocessor together
    model_data = {
        "preprocessor": preprocessor,
        "model": best_model,
        "feature_names": feature_names,
        "use_adr": use_adr,
        "adr_cap": adr_cap,
        "n_components": best_k,
        "covariance_type": best_covariance,
    }

    joblib.dump(model_data, output_dir / "best_gmm_model.pkl")

    # Generate cluster labels and probabilities
    labels = best_model.predict(X_predict)
    probabilities = best_model.predict_proba(X_predict)

    if best_k is None:
        raise ValueError("GMM experiments did not return a component count.")

    output = pd.DataFrame({"Cluster": labels})

    for i in range(best_k):
        output[f"Cluster_{i}_Probability"] = probabilities[:, i]

    output.to_csv(output_dir / "gmm_clustered.csv", index=False)

    print("\nBest GMM model saved!")
    print("Best number of components:", best_k)
    print("Best covariance type:", best_covariance)
    print("Best BIC:", best_model.bic(X_train))
    if X_val_arr is not None:
        print("Validation average log-likelihood:", best_model.score(X_val_arr))

    return model_data, results, output
