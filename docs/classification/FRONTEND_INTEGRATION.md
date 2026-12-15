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
