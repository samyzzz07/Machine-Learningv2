from .models import NN_FEATURES
from .nn_model import build_nn


# ==================== BASELINE PARAMETERS ====================

NN_BASELINE_PARAMS = {
    "hidden_layers": (128, 64, 32),
    "dropout": 0.6,
    "weight_decay": 0.01,
    "learning_rate": 0.001,
    "batch_size": 512,
    "epochs": 12
}


# ==================== FIXED PARAMETERS ====================

NN_FIXED_PARAMS = {
    "class_weight": "balanced"
}


# ==================== MODEL BUILDER ====================

def build_tuned_nn(
    selected_features=None,
    params=None,
    device="cuda",
    verbose=False
):

    if selected_features is None:
        selected_features = NN_FEATURES.copy()

    if params is None:
        params = NN_BASELINE_PARAMS.copy()

    else:
        params = params.copy()

    expected_parameters = set(
        NN_BASELINE_PARAMS.keys()
    )

    if set(params.keys()) != expected_parameters:

        raise ValueError(
            f"Expected parameters: {expected_parameters}. "
            f"Received: {set(params.keys())}"
        )

    # JSON stores tuples as lists.
    # Convert the architecture back to a tuple.

    params["hidden_layers"] = tuple(
        params["hidden_layers"]
    )

    if not selected_features:

        raise ValueError(
            "At least one feature must be selected."
        )

    if len(selected_features) != len(set(selected_features)):

        raise ValueError(
            "Duplicate selected features were found."
        )

    return build_nn(
        selected_features=selected_features,
        hidden_layers=params["hidden_layers"],
        dropout=params["dropout"],
        weight_decay=params["weight_decay"],
        learning_rate=params["learning_rate"],
        batch_size=params["batch_size"],
        epochs=params["epochs"],
        class_weight=NN_FIXED_PARAMS["class_weight"],
        device=device,
        verbose=verbose
    )