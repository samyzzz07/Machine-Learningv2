from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from .feature_transformer import build_preprocessor


HGB_FEATURES = [
    "Agent",
    "Country",
    "LeadTime",
    "CustomerType",
    "arrival_days",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "MarketSegment",
    "total_nights",
    "DistributionChannel",
    "Meal",
    "IsRepeatedGuest",
    "ReservedRoomType"
]


def build_hgb(selected_features=None):

    preprocessor = build_preprocessor()

    # Select the required features
    if selected_features is not None:

        transformers = []

        for name, transformer, columns in preprocessor.transformers:

            remaining = [
                col for col in columns
                if col in selected_features
            ]

            if remaining:
                transformers.append(
                    (name, transformer, remaining)
                )

        preprocessor.set_params(
            transformers=transformers
        )

    model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        early_stopping=False,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline