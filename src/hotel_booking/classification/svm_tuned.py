from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from .models import (
    SVM_FEATURES,
    build_selected_preprocessor
)


# ==================== BASELINE PARAMETERS ====================

SVM_BASELINE_PARAMS = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale"
}

SVM_TUNED_PARAMS = {'C': 3.96764265389711, 'gamma': 'scale', 'kernel': 'rbf'}

# ==================== MULTI-OBJECTIVE TUNED PARAMETERS ====================

SVM_MULTIOBJECTIVE_PARAMS = {
    "kernel": "rbf",
    "C": 0.6071916324115507,
    "gamma": "scale"
}

# ==================== FIXED PARAMETERS ====================

SVM_FIXED_PARAMS = {
    "class_weight": "balanced",
    "cache_size": 1024,
    "shrinking": True,
    "tol": 0.001,
    "max_iter": 200_000
}


# ==================== OPTUNA SEARCH SPACE ====================

def suggest_svm_parameters(trial):

    kernel = trial.suggest_categorical(
        "kernel",
        [
            "rbf",
            "linear",
            "poly",
            "sigmoid"
        ]
    )

    params = {

        "kernel": kernel,

        "C": trial.suggest_float(
            "C",
            0.01,
            100.0,
            log=True
        )
    }

    # Gamma is not used by the linear kernel

    if kernel != "linear":

        gamma_mode = trial.suggest_categorical(
            "gamma_mode",
            ["scale", "numeric"]
        )

        if gamma_mode == "scale":

            params["gamma"] = "scale"

        else:

            params["gamma"] = trial.suggest_float(
                "gamma",
                0.0001,
                1.0,
                log=True
            )

    # Degree is only used by the polynomial kernel

    if kernel == "poly":

        params["degree"] = trial.suggest_int(
            "degree",
            2,
            3
        )

        params["coef0"] = trial.suggest_float(
            "poly_coef0",
            0.0,
            1.0
        )

    # Sigmoid kernel also uses coef0

    elif kernel == "sigmoid":

        params["coef0"] = trial.suggest_float(
            "sigmoid_coef0",
            -1.0,
            1.0
        )

    return params


# ==================== TUNED SVM BUILDER ====================

def build_tuned_svm(
    selected_features=None,
    params=None
):

    if selected_features is None:

        selected_features = SVM_FEATURES

    if params is None:

        params = SVM_BASELINE_PARAMS.copy()

    preprocessor = build_selected_preprocessor(
        selected_features
    )

    # Verify all selected features are used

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

    model = SVC(
        **params,
        **SVM_FIXED_PARAMS
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline

# ==================== FINAL SVM MODEL ====================

def build_final_svm():

    return build_tuned_svm(
        selected_features=SVM_FEATURES,
        params=SVM_MULTIOBJECTIVE_PARAMS.copy()
    )