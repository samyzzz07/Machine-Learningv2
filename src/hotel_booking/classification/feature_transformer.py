from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, StandardScaler, OneHotEncoder


NUMERICAL_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "total_guests",
    "total_nights",
    "arrival_days"
]

CATEGORICAL_FEATURES = [
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "Agent",
    "CustomerType"
]

BINARY_FEATURES = [
    "IsRepeatedGuest",
    "has_agent",
    "has_children",
    "is_prev_canceller"
]


def build_preprocessor(include_additional=False):

    numerical = NUMERICAL_FEATURES.copy()
    categorical = CATEGORICAL_FEATURES.copy()
    binary = BINARY_FEATURES.copy()

    if include_additional:

        numerical.extend([
            "ADR",
            "TotalOfSpecialRequests"
        ])

        categorical.append("DepositType")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False
                ),
                categorical
            ),
            (
                "binary",
                "passthrough",
                binary
            )
        ],

        remainder="drop"
    )

    return preprocessor