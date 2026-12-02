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


def build_preprocessor():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                #RobustScaler(),
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "binary",
                "passthrough",
                BINARY_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor