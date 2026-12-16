from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# ==================== FEATURE GROUPS ====================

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
    "arrival_days",
    # New simple numerical features
    "arrival_month",
    "arrival_dayofweek",
    "booking_days",
    "prev_cancel_ratio",
]

# High-cardinality categories , encoded with scikit-learn TargetEncoder
HIGH_CARD_CATEGORICALS = [
    "Country",
    "Agent",
    "country_agent",
    "country_segment",
    "agent_month",
    "room_month",
]

# Low-cardinality categories , standard OneHotEncoder
LOW_CARD_CATEGORICALS = [
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "CustomerType",
]

BINARY_FEATURES = [
    "IsRepeatedGuest",
    "has_agent",
    "has_children",
    "is_prev_canceller",
]


# ==================== PREPROCESSOR (TRY 2) ====================


def build_preprocessor_try2(include_additional=True, scale_numeric=False):
    """
    Simple, leak-free ColumnTransformer using only built-in scikit-learn encoders:
    - StandardScaler for numerical features (when scale_numeric=True, e.g. LogisticRegression)
    - TargetEncoder for high-cardinality categoricals (fitted safely inside each CV fold)
    - OneHotEncoder for small categoricals
    - passthrough for binary flags
    """
    numerical = NUMERICAL_FEATURES.copy()
    low_cat = LOW_CARD_CATEGORICALS.copy()

    if include_additional:
        numerical.extend(
            [
                "ADR",
                "TotalOfSpecialRequests",
                "adr_per_person",
                "total_revenue",
            ]
        )
        low_cat.append("DepositType")

    num_transformer = StandardScaler() if scale_numeric else "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", num_transformer, numerical),
            ("high_cat", TargetEncoder(random_state=42), HIGH_CARD_CATEGORICALS),
            (
                "low_cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False,
                ),
                low_cat,
            ),
            ("binary", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
    )

    return preprocessor
