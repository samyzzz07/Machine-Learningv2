from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .models import (
    LR_FEATURES,
    build_selected_preprocessor
)


# ==================== BASELINE PARAMETERS ====================

LR_BASELINE_PARAMS = {
    "C": 1.0,
    "solver": "lbfgs",
    "penalty": "l2",
    "l1_ratio": None
}

# ==================== FINAL TUNED PARAMETERS ====================

LR_TUNED_PARAMS = {
    "C": 0.4011159336239931,
    "solver": "liblinear",
    "penalty": "l2",
    "l1_ratio": None
}


# ==================== OPTUNA SEARCH SPACE ====================

def suggest_lr_parameters(trial):

    configuration = trial.suggest_categorical(
        "solver_penalty",
        [
            "lbfgs_l2",
            "liblinear_l1",
            "liblinear_l2",
            "saga_l1",
            "saga_l2",
            "saga_elasticnet"
        ]
    )

    solver, penalty = configuration.split("_")

    params = {

        "C": trial.suggest_float(
            "C",
            0.0001,
            100.0,
            log=True
        ),

        "solver": solver,

        "penalty": penalty,

        "l1_ratio": None
    }

    # Elastic Net requires l1_ratio
    if penalty == "elasticnet":

        params["l1_ratio"] = trial.suggest_float(
            "l1_ratio",
            0.05,
            0.95
        )

    return params


# ==================== TUNED LR MODEL ====================

def build_tuned_lr(
    selected_features=None,
    params=None
):

    if selected_features is None:
        selected_features = LR_FEATURES

    if params is None:
        params = LR_BASELINE_PARAMS.copy()

    preprocessor = build_selected_preprocessor(
        selected_features
    )

    # Verify that every selected feature is used
    used_features = [
        col
        for _, _, columns in preprocessor.transformers
        for col in columns
    ]

    if (
        set(used_features) != set(selected_features)
        or len(used_features) != len(selected_features)
    ):

        raise ValueError(
            "Selected features do not match transformer features."
        )

    model = LogisticRegression(
        **params,
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline

# ==================== FINAL LR MODEL ====================

def build_final_lr():

    return build_tuned_lr(
        selected_features=LR_FEATURES,
        params=LR_TUNED_PARAMS.copy()
    )