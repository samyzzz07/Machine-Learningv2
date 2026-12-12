from .models import NN_FEATURES
from .nn_tuned import build_tuned_nn


# ==================== SINGLE-OBJECTIVE PARAMETERS ====================

NN_SINGLE_OBJECTIVE_PARAMS = {
    "hidden_layers": (256, 128, 64),
    "dropout": 0.4555382641767991,
    "weight_decay": 0.014504494985820238,
    "learning_rate": 0.0010520425694902009,
    "batch_size": 128,
    "epochs": 17
}


# ==================== BEST ACCEPTED SINGLE-OBJECTIVE PARAMETERS ====================

NN_ACCEPTED_SINGLE_PARAMS = {
    "hidden_layers": (256, 128, 64),
    "dropout": 0.41943273271146414,
    "weight_decay": 0.0019321058906260735,
    "learning_rate": 0.007367439805308413,
    "batch_size": 256,
    "epochs": 5
}


# ==================== FINAL MULTI-OBJECTIVE PARAMETERS ====================

# Selected trial: 139
# Validation ROC-AUC: 86.9669%
# Generalization gap: 1.4617 pp

NN_TUNED_PARAMS = {
    "hidden_layers": (256, 128, 64, 32),
    "dropout": 0.5005575058716043,
    "weight_decay": 0.038403004190988556,
    "learning_rate": 0.00025081156860452336,
    "batch_size": 128,
    "epochs": 16
}


# ==================== FINAL MODEL BUILDER ====================

def build_final_nn(
    device="cuda",
    verbose=False
):

    return build_tuned_nn(
        selected_features=NN_FEATURES.copy(),
        params=NN_TUNED_PARAMS.copy(),
        device=device,
        verbose=verbose
    )