"""Predict GMM cluster assignments and probabilities using the saved preprocessor."""

from pathlib import Path

import joblib
import pandas as pd

from hotel_booking.clustering.config import USE_ADR
from hotel_booking.clustering.preprocessing.data_loader import as_dense_float, engineer_features

MODEL_PATH = Path(__file__).resolve().parents[1] / "outputs" / "gmm" / "best_gmm_model.pkl"


def predict_gmm(new_data, model_path=MODEL_PATH):
    saved = joblib.load(model_path)

    preprocessor = saved.get("preprocessor")
    model = saved["model"]
    feature_names = saved.get("feature_names")
    use_adr = saved.get("use_adr", USE_ADR)
    adr_cap = saved.get("adr_cap")

    if preprocessor is not None:
        if not isinstance(new_data, pd.DataFrame):
            raise TypeError("new_data must be a pandas DataFrame when a preprocessor is saved.")

        data = new_data
        if feature_names is not None and any(col not in data.columns for col in feature_names):
            data = engineer_features(data, use_adr=use_adr, adr_cap=adr_cap)
        elif use_adr and adr_cap is not None and "ADR" in data.columns:
            data = data.copy()
            data["ADR_clipped"] = data["ADR"].clip(lower=0, upper=adr_cap)

        if feature_names is not None:
            data = data[feature_names]

        X_processed = as_dense_float(preprocessor.transform(data))
    else:
        data = new_data
        if isinstance(data, pd.DataFrame) and feature_names is not None:
            if all(col in data.columns for col in feature_names):
                data = data[feature_names]
        X_processed = as_dense_float(data)

    labels = model.predict(X_processed)
    probabilities = model.predict_proba(X_processed)

    result = pd.DataFrame({"Cluster": labels})

    for i in range(model.n_components):
        result[f"Cluster_{i}_Probability"] = probabilities[:, i]

    return result
