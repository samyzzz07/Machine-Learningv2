
import argparse
import joblib
import numpy as np
import pandas as pd
from .preprocessing import preprocess_new_bookings
from pathlib import Path

from .nested_stacking_experiments import (
    ROOT,
    get_scores
)


# ==================== CONFIGURATION ====================

MODEL_PATH = (
    ROOT
    / "outputs/models/classification"
    / "final_stacking_model.joblib"
)


# ==================== PREDICTOR CLASS ====================

class HotelCancellationPredictor:

    def __init__(self, model_path=MODEL_PATH):

        model_path = Path(model_path)

        if not model_path.exists():

            raise FileNotFoundError(
                f"Saved model not found: {model_path}"
            )

        self.bundle = joblib.load(model_path)

        self.base_models = self.bundle["base_models"]

        self.meta_model = self.bundle["meta_model"]

        self.members = self.bundle["members"]

        self.features = self.bundle["features"]

        self.threshold = self.bundle["threshold"]

        print("Final stacking model loaded successfully.")


    # ==================== VALIDATE INPUT ====================

    def validate_input(self, data):

        if isinstance(data, dict):

            data = pd.DataFrame([data])

        if not isinstance(data, pd.DataFrame):

            raise TypeError(
                "Input must be a dictionary or DataFrame."
            )

        if data.empty:

            raise ValueError("Input data is empty.")

        if data.columns.duplicated().any():

            raise ValueError(
                "Input contains duplicate column names."
            )
        
        if "date" in data.columns:
             data = preprocess_new_bookings(data)
             
        missing_features = [
            
            feature

            for feature in self.features

            if feature not in data.columns
        ]

        if missing_features:

            raise ValueError(
                f"Missing features: {missing_features}"
            )

        # Preserve the original training feature order.

        X = data[self.features].copy()

        return X


    # ==================== PREDICT ====================

    def predict(self, data):

        X = self.validate_input(data)

        base_scores = {}

        # Generate predictions from each saved model.

        for name in self.members:

            base_scores[name] = get_scores(
                self.base_models[name],
                X
            )

        # Construct the meta-model input.

        meta_X = np.column_stack([

            base_scores[name]

            for name in self.members
        ])

        # Generate final stacking probabilities.

        final_scores = get_scores(
            self.meta_model,
            meta_X
        )

        # Convert scores into predicted classes.

        predictions = (
            final_scores >= self.threshold
        ).astype(int)

        # Create prediction results.

        results = pd.DataFrame({

            "HGB_probability": base_scores["HGB"],

            "RF_probability": base_scores["RF"],

            "NN_probability": base_scores["NN"],

            "cancellation_probability": final_scores,

            "cancellation_percentage": (
                final_scores * 100
            ),

            "prediction": predictions,

            "prediction_label": np.where(

                predictions == 1,

                "Canceled",

                "Not canceled"
            )

        }, index=X.index)

        return results


# ==================== COMMAND LINE ====================

def main():

    parser = argparse.ArgumentParser(

        description="Hotel booking cancellation prediction"
    )

    parser.add_argument(

        "--input",

        required=True,

        help="Path to processed input CSV"
    )

    parser.add_argument(

        "--output",

        default="predictions.csv",

        help="Path to save prediction results"
    )

    parser.add_argument(

        "--limit",

        type=int,

        default=None,

        help="Maximum number of bookings to predict"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error("--limit must be positive.")

    # Load saved model.

    predictor = HotelCancellationPredictor()

    # Read hotel booking data.

    data = pd.read_csv(args.input)

    if args.limit is not None:

        data = data.head(args.limit)

    # Predict cancellation.

    results = predictor.predict(data)

    # Combine input and predictions.

    output = pd.concat(
        [data, results],
        axis=1
    )

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 80)

    print("PREDICTION RESULTS")

    print("=" * 80)

    print(
        results.round(4).to_string(index=False)
    )

    print("\nTotal bookings:", len(results))

    print(
        "Predicted cancellations:",
        int(results["prediction"].sum())
    )

    print(
        "Predicted non-cancellations:",
        int((results["prediction"] == 0).sum())
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":

    main()
