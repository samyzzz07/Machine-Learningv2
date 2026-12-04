from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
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


RF_FEATURES = [
    "Country",
    "Agent",
    "LeadTime",
    "CustomerType",
    "arrival_days",
    "MarketSegment",
    "Meal",
    "is_prev_canceller",
    "PreviousCancellations",
    "DistributionChannel",
    "PreviousBookingsNotCanceled",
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

# def build_rf(selected_features=None):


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

    # model = RandomForestClassifier(
    #     n_estimators=100,
    #     max_depth=None,
    #     min_samples_split=2,
    #     min_samples_leaf=1,
    #     max_features="sqrt",
    #     bootstrap=True,
    #     random_state=42,
    #     n_jobs=-1
    # )
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,    
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline

def build_rf(selected_features=None, class_weight=None):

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

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline