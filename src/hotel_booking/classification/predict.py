
import argparse

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .preprocessing import preprocess_new_bookings

from .nested_stacking_experiments import (
    ROOT,
    get_scores,
)


# ==================== CONFIGURATION ====================

MODEL_PATH = (
    ROOT
    / "outputs/models/classification"
    / "final_stacking_model.joblib"
)


# ==================== PREDICTOR ====================

class HotelCancellationPredictor:

    def __init__(self, model_path=MODEL_PATH):

        model_path = Path(model_path)

        if not model_path.exists():

            raise FileNotFoundError(
                f"Saved model not found: {model_path}"
            )

        self.bundle = joblib.load(model_path)

        self.model_name = self.bundle["model_name"]

        self.base_models = self.bundle["base_models"]

        self.meta_model = self.bundle["meta_model"]

        self.members = self.bundle["members"]

        self.features = self.bundle["features"]

        self.threshold = self.bundle["threshold"]

        print("Final stacking model loaded successfully.")

        print("Model:", self.model_name)

        print("Members:", " + ".join(self.members))


    # ==================== INPUT VALIDATION ====================

    def validate_input(self, data):

        if isinstance(data, dict):

            data = pd.DataFrame([data])

        if not isinstance(data, pd.DataFrame):

            raise TypeError(
                "Input must be a dictionary or DataFrame."
            )

        if data.empty:

            raise ValueError("Input data is empty.")

        data = data.copy()

        data.columns = data.columns.str.strip()

        if data.columns.duplicated().any():

            raise ValueError(
                "Input contains duplicate columns."
            )

        # Handle cleaned booking records.

        if "date" in data.columns:

            data = preprocess_new_bookings(data)

        missing = [
            feature
            for feature in self.features
            if feature not in data.columns
        ]

        if missing:

            raise ValueError(
                f"Missing features: {missing}"
            )

        # Preserve the feature order used in training.

        return data[self.features].copy()


    # ==================== PREDICT ====================

    def predict(self, data):

        X = self.validate_input(data)

        base_scores = {}

        # Predict using all saved base classifiers.

        for name in self.members:

            base_scores[name] = get_scores(
                self.base_models[name],
                X,
            )

        # Preserve the exact meta-model feature order.

        meta_X = np.column_stack([
            base_scores[name]
            for name in self.members
        ])

        final_scores = get_scores(
            self.meta_model,
            meta_X,
        )

        predictions = (
            final_scores >= self.threshold
        ).astype(int)

        results = pd.DataFrame(index=X.index)

        # Dynamically generate classifier score columns.

        for name in self.members:

            model = self.base_models[name]

            suffix = (
                "probability"
                if hasattr(model, "predict_proba")
                else "score"
            )

            results[f"{name}_{suffix}"] = (
                base_scores[name]
            )

        results["cancellation_probability"] = (
            final_scores
        )

        results["cancellation_percentage"] = (
            final_scores * 100
        )

        results["prediction"] = predictions

        results["prediction_label"] = np.where(
            predictions == 1,
            "Canceled",
            "Not canceled",
        )

        return results


# ==================== COMMAND LINE ====================

def main():

    parser = argparse.ArgumentParser(
        description="Hotel booking cancellation prediction"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV",
    )

    parser.add_argument(
        "--output",
        default="predictions.csv",
    )

    parser.add_argument(
        "--model",
        default=str(MODEL_PATH),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error("--limit must be positive.")

    predictor = HotelCancellationPredictor(
        args.model
    )

    data = pd.read_csv(args.input)

    if args.limit is not None:

        data = data.head(args.limit)

    results = predictor.predict(data)

    output = pd.concat(
        [data, results],
        axis=1,
    )

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 90)

    print("PREDICTION RESULTS")

    print("=" * 90)

    print(
        results.round(4).to_string(index=False)
    )

    print("\nTotal bookings:", len(results))

    print(
        "Predicted cancellations:",
        int(results["prediction"].sum()),
    )

    print(
        "Predicted non-cancellations:",
        int((results["prediction"] == 0).sum()),
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":

    main()
