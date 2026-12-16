"""Inference for individually exported classifiers and the official stack.

Run as python -m hotel_booking.classification.predict_any --help.
Only load trusted artifacts produced by your team.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .nested_stacking_experiments import get_scores
from .predict import MODEL_PATH, HotelCancellationPredictor
from .preprocessing import preprocess_new_bookings

ROOT = MODEL_PATH.parent
STACK_ID = "stacking/exp10"
DATE_PARTS = ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"]
MONTHS = {
    name.lower(): i
    for i, name in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ],
        1,
    )
}
ENGINEERED = {
    "has_agent",
    "total_guests",
    "total_nights",
    "has_children",
    "is_prev_canceller",
    "arrival_days",
}


def prepare_input(data, features):
    """Accept processed features, cleaned booking rows or H2 date-part rows."""
    if isinstance(data, dict):
        data = pd.DataFrame([data])
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Input must be a nonempty DataFrame or booking dictionary.")
    df = data.copy()
    df.columns = df.columns.astype(str).str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate input columns.")
    if "date" not in df and all(c in df for c in DATE_PARTS):
        month_text = df[DATE_PARTS[1]].astype(str).str.strip().str.lower()
        month = pd.to_numeric(month_text, errors="coerce").fillna(month_text.map(MONTHS))
        df["date"] = pd.to_datetime(
            {
                "year": pd.to_numeric(df[DATE_PARTS[0]], errors="raise"),
                "month": month,
                "day": pd.to_numeric(df[DATE_PARTS[2]], errors="raise"),
            },
            errors="raise",
        )
    if "date" in df:
        required = set(features) - ENGINEERED
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"Missing booking fields: {missing}")
        df = preprocess_new_bookings(df)
    missing = [c for c in features if c not in df]
    if missing:
        raise ValueError(
            f"Missing processed features: {missing}. Supply cleaned booking fields and date, or all processed features."
        )
    df = df.loc[:, features].copy()
    # Match training-time imputations for already-processed input, too.
    for col, value in (("Children", 0), ("Country", "Unknown"), ("Agent", 0)):
        if col in df:
            df[col] = df[col].fillna(value)
    if df.isna().any().any():
        raise ValueError(f"Missing values in: {df.columns[df.isna().any()].tolist()}")
    return df


def available_models(model_dir=ROOT):
    root = Path(model_dir)
    individual = root / "individual"
    ids = [
        p.relative_to(individual).with_suffix("").as_posix() for p in individual.rglob("*.joblib")
    ]
    if (root / "final_stacking_model.joblib").is_file():
        ids.append(STACK_ID)
    return sorted(ids)


class AnyCancellationPredictor:
    """Load exactly one trained model. Reuse this object across app requests."""

    def __init__(self, model_id, model_dir=ROOT):
        sklearn.set_config(enable_metadata_routing=True)
        self.model_id = model_id
        root = Path(model_dir)
        if model_id not in available_models(root):
            raise ValueError(f"Unknown or missing model: {model_id}. Use available_models().")
        if model_id == STACK_ID:
            self.stack = HotelCancellationPredictor(root / "final_stacking_model.joblib")
            self.features = list(self.stack.features)
            self.threshold = float(self.stack.threshold)
            self.score_kind = "probability"
        else:
            self.stack = None
            artifact = joblib.load(root / "individual" / (model_id + ".joblib"))
            if artifact["model_id"] != model_id:
                raise ValueError("Artifact ID mismatch.")
            self.pipeline = artifact["pipeline"]
            self.features = list(artifact["features"])
            self.threshold = float(artifact["threshold"])
            self.score_kind = artifact["score_kind"]

    def predict(self, data):
        X = prepare_input(data, self.features)
        if self.stack is not None:
            result = self.stack.predict(X)
            scores = result["cancellation_probability"].to_numpy(dtype=float)
        else:
            scores = get_scores(self.pipeline, X)
        predicted = (scores >= self.threshold).astype(int)
        result = pd.DataFrame(
            {
                "model_id": self.model_id,
                "score_kind": self.score_kind,
                "score": scores,
                "threshold": self.threshold,
                "prediction": predicted,
                "prediction_label": np.where(predicted == 1, "Canceled", "Not canceled"),
            },
            index=X.index,
        )
        if self.score_kind == "probability":
            result["cancellation_probability"] = scores
        # SVC margins are decision scores, never cancellation probabilities.
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--model", default=STACK_ID, help="Model ID or 'all'")
    parser.add_argument("--model-dir", type=Path, default=ROOT)
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/results/individual_predictions.csv")
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    ids = available_models(args.model_dir)
    if args.list:
        print("\n".join(ids) or "No fitted model files found.")
        return
    if args.input is None:
        parser.error("--input is required unless using --list")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    data = pd.read_csv(args.input)
    if args.limit is not None:
        data = data.head(args.limit)
    chosen = ids if args.model == "all" else [args.model]
    if not chosen:
        raise RuntimeError("No fitted models available.")
    frames = []
    metrics = []
    # Evaluate only if actual binary labels are supplied; never use them as inputs.
    label = next((c for c in data if str(c).strip() == "IsCanceled"), None)
    y = pd.to_numeric(data[label], errors="raise") if label is not None else None
    if y is not None and not y.isin([0, 1]).all():
        raise ValueError("IsCanceled must contain only 0 and 1.")
    for model_id in chosen:
        predictor = AnyCancellationPredictor(model_id, args.model_dir)
        result = predictor.predict(data)
        result.insert(0, "row_number", np.arange(1, len(data) + 1))
        if y is not None:
            from sklearn.metrics import (
                accuracy_score,
                average_precision_score,
                confusion_matrix,
                f1_score,
                precision_score,
                recall_score,
                roc_auc_score,
            )

            result["actual"] = y.to_numpy()
            pred = result["prediction"]
            score = result["score"]
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            metrics.append(
                dict(
                    model_id=model_id,
                    samples=len(y),
                    accuracy=accuracy_score(y, pred),
                    precision=precision_score(y, pred, zero_division=0),
                    recall=recall_score(y, pred, zero_division=0),
                    f1=f1_score(y, pred, zero_division=0),
                    roc_auc=roc_auc_score(y, score) if y.nunique() == 2 else None,
                    pr_auc=average_precision_score(y, score) if y.nunique() == 2 else None,
                    tn=tn,
                    fp=fp,
                    fn=fn,
                    tp=tp,
                )
            )
        frames.append(result)
        print(f"PREDICTED: {model_id} ({len(result)} rows)", flush=True)
        del predictor
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(args.output, index=False)
    print("Predictions:", args.output)
    if metrics:
        metrics_path = args.output.with_name(args.output.stem + "_metrics.csv")
        pd.DataFrame(metrics).to_csv(metrics_path, index=False)
        print("Labeled-data metrics:", metrics_path)


if __name__ == "__main__":
    main()
