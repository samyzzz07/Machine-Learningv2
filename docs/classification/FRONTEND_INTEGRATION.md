# Frontend integration

## Setup

Install the compatible environment and editable package from the repository root. Obtain the trusted Experiment 10 artifact and matching metadata; place them in `outputs/models/classification/`. Load the predictor once per application process (or use the frontend framework's resource cache). The actual frontend is maintained separately.

```python
from hotel_booking.classification.predict import HotelCancellationPredictor

predictor = HotelCancellationPredictor()
assert predictor.model_name == "Exp 10 - Enhanced All Five"
```

The neural network is serialized on CPU and inference was verified with CUDA disabled. Matching package versions are still necessary.

## Single booking

Supply the following 19 booking attributes and arrival date. The illustrative values are not dataset-derived predictions.

```python
booking = {
    "LeadTime": 30,
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 2,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "Meal": "BB",
    "Country": "PRT",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A",
    "DepositType": "No Deposit",
    "Agent": 0,
    "CustomerType": "Transient",
    "ADR": 100.0,
    "TotalOfSpecialRequests": 0,
    "date": "2017-07-01",
}
result = predictor.predict(booking).iloc[0]
print(result["prediction_label"], result["cancellation_percentage"])
```

The `date` field triggers generation of the six engineered predictors. Without `date`, supply all 25 processed features, including `has_agent`, `total_guests`, `total_nights`, `has_children`, `is_prev_canceller`, and `arrival_days`. Raw hotel arrival year/month/day fields are not automatically combined by this interface. No `IsCanceled` label or later reservation status is required. Validate form values, types, categorical choices, dates and nonnegative counts in the UI; the current predictor does not enforce every business rule.

## Batch prediction

```python
import pandas as pd

bookings = pd.read_csv("data/processed/H2_cleaned.csv")
results = predictor.predict(bookings.head(10))
```

The returned DataFrame retains input row indices. The CLI can also produce a combined input-and-prediction CSV:

```powershell
python -m hotel_booking.classification.predict --input data/processed/H2_cleaned.csv --output outputs/results/predictions.csv --limit 10
```

## Output contract

| Column | Meaning |
|---|---|
| HGB_probability | HGB positive-class score |
| RF_LDA_probability | RF + LDA positive-class score |
| NN_PCA_LDA_probability | NN + PCA/LDA positive-class score |
| SVM_score | SVM decision score, not a probability |
| LR_LDA_probability | LR + LDA positive-class score |
| cancellation_probability | Final uncalibrated score in [0, 1] |
| cancellation_percentage | Final score times 100 |
| prediction | 1 if score >= 0.5; otherwise 0 |
| prediction_label | Canceled or Not canceled |

Present the final percentage as an estimated cancellation risk score, not a guaranteed real-world probability. Do not interpret the SVM score as a percentage. Handle missing model files and invalid data with clear error messages. The 10-row CLI smoke test, single/batch consistency, missing/empty input and CUDA-disabled prediction checks passed locally; actual frontend testing remains pending.

## Universal model selection and inference

The classification deployment provides 36 fitted models:

- 5 baseline models.
- 5 tuned models.
- 25 dimensionality reduction variants.
- 1 final stacking ensemble (Experiment 10).

All models can perform inference without retraining.

### Discover available models

```python
from hotel_booking.classification.predict_any import (
    available_models,
    AnyCancellationPredictor,
)

model_ids = available_models()
print(model_ids)
```

Use the returned model IDs to populate the frontend model
selection dropdown instead of hardcoding the available models.

### Load a selected model

```python
predictor = AnyCancellationPredictor("tuned/hgb")
```

For the official stacking ensemble:

```python
predictor = AnyCancellationPredictor("stacking/exp10")
```

Cache the loaded predictor by model ID to avoid loading the
same fitted pipeline for every prediction request.

### Single booking prediction

Use the booking dictionary defined earlier in this guide.

```python
result = predictor.predict(booking)
print(result)
```

### Batch prediction

```python
import pandas as pd

bookings = pd.read_csv("data/processed/H2_cleaned.csv")
results = predictor.predict(bookings.head(10))
```

The universal interface supports processed features, cleaned
booking fields with a date, and raw arrival year, month and
day fields. Use the full booking schema shown earlier.

### Universal output contract

| Column | Meaning |
|---|---|
| model_id | Selected model identifier |
| score_kind | probability or decision_score |
| score | Positive-class probability score or decision score |
| threshold | Classification decision threshold |
| prediction | Binary prediction: 0 or 1 |
| prediction_label | Canceled or Not canceled |
| cancellation_probability | Available only for probability-based models |

Probability-based classifiers use a threshold of 0.5.
SVM decision scores use a threshold of 0.0.

Never display an SVM decision score as a cancellation
percentage. Probability-based scores are not independently
calibrated risk estimates.

### Command-line inference

List the available trained models:

```powershell
python -m hotel_booking.classification.predict_any --list
```

Predict using one selected model:

```powershell
python -m hotel_booking.classification.predict_any --model tuned/hgb --input data/processed/H2_cleaned.csv --limit 10
```

Predict using every available model:

```powershell
python -m hotel_booking.classification.predict_any --model all --input data/processed/H2_cleaned.csv --output outputs/results/all_model_predictions.csv --limit 10
```

When IsCanceled labels are supplied, the CLI also exports
evaluation metrics. These metrics describe the supplied
records and must not be presented as independent test
performance unless the records belong to an untouched test set.

### Frontend requirements

- Support model selection from the discovered model IDs.
- Support single booking and batch CSV prediction.
- Display the prediction label and appropriate score.
- Distinguish decision scores from probabilities.
- Display experimental comparisons using the curated report CSVs.
- Handle missing model artifacts and invalid input.
- Load only trusted model artifacts.
- Never trigger model training during normal prediction.

### Verification status

All 36 fitted models passed a local 10-row inference smoke
test, producing 360 predictions without retraining.

The actual frontend integration and validation on additional
input formats remain pending.
