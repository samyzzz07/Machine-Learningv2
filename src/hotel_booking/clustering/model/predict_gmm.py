
from pathlib import Path
import joblib
import pandas as pd


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "gmm"
    / "best_gmm_model.pkl"
)


def predict_gmm(new_data):

    saved = joblib.load(MODEL_PATH)

    scaler = saved["scaler"]
    model = saved["model"]
    feature_names = saved["feature_names"]

    if feature_names is not None:
        new_data = new_data[feature_names]

    X_scaled = scaler.transform(new_data)

    labels = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)

    result = pd.DataFrame({
        "Cluster": labels
    })

    for i in range(model.n_components):
        result[f"Cluster_{i}_Probability"] = probabilities[:, i]

    return result
