from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from .models import (
    RF_FEATURES,
    build_selected_preprocessor
)


# ==================== BASELINE PARAMETERS ====================

RF_BASELINE_PARAMS = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "criterion": "gini",
    "bootstrap": True,
    "max_samples": None
}

# ==================== FINAL TUNED PARAMETERS ====================

RF_TUNED_PARAMS = {
    "n_estimators": 500,
    "max_depth": 30,
    "min_samples_split": 14,
    "min_samples_leaf": 1,
    "max_features": 0.25,
    "criterion": "entropy",
    "bootstrap": True,
    "max_samples": 0.85
}

# ==================== OPTUNA SEARCH SPACE ====================

def suggest_rf_parameters(trial):

    params = {

        "n_estimators": trial.suggest_int(
            "n_estimators",
            100,
            500,
            step=50
        ),

        "max_depth": trial.suggest_categorical(
            "max_depth",
            [None, 10, 20, 30, 40]
        ),

        "min_samples_split": trial.suggest_int(
            "min_samples_split",
            2,
            20,
            step=2
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            1,
            12
        ),

        "max_features": trial.suggest_categorical(
            "max_features",
            ["sqrt", "log2", 0.1, 0.25, 0.5]
        ),

        "criterion": trial.suggest_categorical(
            "criterion",
            ["gini", "entropy"]
        ),

        "bootstrap": trial.suggest_categorical(
            "bootstrap",
            [True, False]
        )
    }

    # max_samples requires bootstrap=True
    if params["bootstrap"]:

        params["max_samples"] = trial.suggest_categorical(
            "max_samples",
            [None, 0.7, 0.85]
        )

    else:

        params["max_samples"] = None

    return params


# ==================== TUNED RF MODEL ====================

def build_tuned_rf(
    selected_features=None,
    params=None
):

    if selected_features is None:
        selected_features = RF_FEATURES

    if params is None:
        params = RF_BASELINE_PARAMS.copy()

    preprocessor = build_selected_preprocessor(
        selected_features
    )

    # Verify that every selected feature is used
    used_features = [
        col
        for _, _, columns in preprocessor.transformers
        for col in columns
    ]

    if set(used_features) != set(selected_features):

        missing = set(selected_features) - set(used_features)

        raise ValueError(
            f"Missing transformer features: {missing}"
        )

    model = RandomForestClassifier(
        **params,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline

# ==================== FINAL RF MODEL ====================

def build_final_rf():

    return build_tuned_rf(
        selected_features=RF_FEATURES,
        params=RF_TUNED_PARAMS.copy()
    )