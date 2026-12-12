from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from .feature_transformer import build_preprocessor
from .preprocessing import ADDITIONAL_FEATURES
   

# ==================== HGB FEATURES ====================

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
    "ReservedRoomType",
    "ADR",
    "DepositType",
    "TotalOfSpecialRequests"
]


# ==================== RF FEATURES ====================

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
    "ReservedRoomType",
    "ADR",
    "DepositType",
    "TotalOfSpecialRequests"
]
# ==================== LR FEATURES ====================

LR_FEATURES = [
    "Agent",
    "Country",
    "TotalOfSpecialRequests",
    "CustomerType",
    "LeadTime",
    "is_prev_canceller",
    "DepositType",
    "DistributionChannel",
    "PreviousBookingsNotCanceled",
    "arrival_days",
    "IsRepeatedGuest",
    "StaysInWeekNights",
    "MarketSegment",
    "total_nights"
]   

# ==================== SVM FEATURES ====================

SVM_FEATURES = [
    "Agent",
    "Country",
    "TotalOfSpecialRequests",
    "CustomerType",
    "LeadTime",
    "arrival_days",
    "PreviousCancellations",
    "total_nights",
    "StaysInWeekNights",
    "MarketSegment",
    "ADR",
    "DepositType",
    "PreviousBookingsNotCanceled"
]

NN_FEATURES = [
    "Agent",
    "Country",
    "TotalOfSpecialRequests",
    "CustomerType",
    "LeadTime",
    "arrival_days",
    "is_prev_canceller",
    "MarketSegment",
    "DepositType",
    "PreviousBookingsNotCanceled",
    "total_nights",
    "ADR"
]

# ==================== PREPROCESSOR ====================

def build_selected_preprocessor(selected_features=None):

    include_additional = (
        selected_features is not None
        and any(
            feature in selected_features
            for feature in ADDITIONAL_FEATURES
        )
    )

    preprocessor = build_preprocessor(
        include_additional=include_additional
    )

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

    return preprocessor


# ==================== HGB MODEL ====================

def build_hgb(selected_features=None, class_weight=None):

    preprocessor = build_selected_preprocessor(
        selected_features
    )

    model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        early_stopping=False,
        class_weight=class_weight,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline


# ==================== RANDOM FOREST MODEL ====================

def build_rf(selected_features=None, class_weight=None):

    preprocessor = build_selected_preprocessor(
        selected_features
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


# ==================== SVM MODEL ====================

def build_svm(
    selected_features=None,
    C=1.0,
    gamma="scale",
    class_weight=None
):

    preprocessor = build_selected_preprocessor(
        selected_features
    )

    model = SVC(
        kernel="rbf",
        C=C,
        gamma=gamma,
        class_weight=class_weight,
        cache_size=1024,
        shrinking=True,
        tol=0.001,
        max_iter=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline

# ==================== LOGISTIC REGRESSION MODEL ====================

def build_lr(
    selected_features=None,
    C=1.0,
    class_weight=None
):

    preprocessor = build_selected_preprocessor(
        selected_features
    )

    model = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=2000,
        class_weight=class_weight,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline