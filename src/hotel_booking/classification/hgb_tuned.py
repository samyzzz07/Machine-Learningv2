from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from .models import (
    HGB_FEATURES,
    build_selected_preprocessor
)


# ==================== BASELINE PARAMETERS ====================

HGB_BASELINE_PARAMS = {
    "learning_rate": 0.1,
    "max_iter": 100,
    "max_leaf_nodes": 31,
    "max_depth": None,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "max_bins": 255
}

# ==================== FINAL TUNED PARAMETERS ====================

HGB_TUNED_PARAMS = {
    "learning_rate": 0.040560508044367595,
    "max_iter": 350,
    "max_leaf_nodes": 15,
    "max_depth": None,
    "min_samples_leaf": 80,
    "l2_regularization": 1.0,
    "max_bins": 128
}

# ==================== OPTUNA SEARCH SPACE ====================

def suggest_hgb_parameters(trial):

    params = {

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.2,
            log=True
        ),

        "max_iter": trial.suggest_int(
            "max_iter",
            100,
            500,
            step=50
        ),

        "max_leaf_nodes": trial.suggest_int(
            "max_leaf_nodes",
            15,
            127,
            step=16
        ),

        "max_depth": trial.suggest_categorical(
            "max_depth",
            [None, 4, 6, 8, 12]
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            5,
            60,
            step=5
        ),

        "l2_regularization": trial.suggest_categorical(
            "l2_regularization",
            [0.0, 0.001, 0.01, 0.1, 1.0, 5.0, 10.0]
        ),

        "max_bins": trial.suggest_categorical(
            "max_bins",
            [64, 128, 255]
        )
    }

    return params


# ==================== TUNED HGB MODEL ====================

def build_tuned_hgb(
    selected_features=None,
    params=None
):

    if selected_features is None:
        selected_features = HGB_FEATURES

    if params is None:
        params = HGB_BASELINE_PARAMS.copy()

    preprocessor = build_selected_preprocessor(
        selected_features
    )

    model = HistGradientBoostingClassifier(
        **params,
        class_weight="balanced",
        early_stopping=False,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline

# ==================== FINAL HGB MODEL ====================

def build_final_hgb():

    return build_tuned_hgb(
        selected_features=HGB_FEATURES,
        params=HGB_TUNED_PARAMS.copy()
    )