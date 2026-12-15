"""Central registry for baseline and finalized classification models."""

import torch

from .models import (
    HGB_FEATURES,
    RF_FEATURES,
    LR_FEATURES,
    SVM_FEATURES,
    NN_FEATURES,
    build_hgb,
    build_rf,
    build_svm,
)

from .hgb_tuned import build_final_hgb
from .rf_tuned import build_final_rf
from .svm_tuned import build_final_svm

from .lr_tuned import (
    LR_BASELINE_PARAMS,
    build_tuned_lr,
    build_final_lr,
)

from .nn_tuned import (
    NN_BASELINE_PARAMS,
    build_tuned_nn,
)

from .nn_final import build_final_nn


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==================== BASELINE MODELS ====================

def build_baseline_models(device=DEVICE):

    return {
        "HGB": build_hgb(
            HGB_FEATURES,
            class_weight="balanced",
        ),

        "RF": build_rf(
            RF_FEATURES,
            class_weight="balanced",
        ),

        "LR": build_tuned_lr(
            selected_features=LR_FEATURES,
            params=LR_BASELINE_PARAMS.copy(),
        ),

        "SVM": build_svm(
            selected_features=SVM_FEATURES,
            C=1.0,
            gamma="scale",
            class_weight="balanced",
        ),

        "NN": build_tuned_nn(
            selected_features=NN_FEATURES,
            params=NN_BASELINE_PARAMS.copy(),
            device=device,
            verbose=False,
        ),
    }


# ==================== TUNED MODELS ====================

def build_tuned_models(device=DEVICE):

    return {
        "HGB": build_final_hgb(),

        "RF": build_final_rf(),

        "LR": build_final_lr(),

        "SVM": build_final_svm(),

        "NN": build_final_nn(
            device=device,
            verbose=False,
        ),
    }


# ==================== SELECTED FEATURES ====================

def get_selected_features():

    return {
        "HGB": list(HGB_FEATURES),
        "RF": list(RF_FEATURES),
        "LR": list(LR_FEATURES),
        "SVM": list(SVM_FEATURES),
        "NN": list(NN_FEATURES),
    }


# ==================== COMPLETE MODEL REGISTRY ====================

def build_all_models(device=DEVICE):

    baseline = build_baseline_models(device)
    tuned = build_tuned_models(device)

    return {
        name: {
            "baseline": baseline[name],
            "tuned": tuned[name],
        }
        for name in baseline
    }


# ==================== CONFIGURATION VERIFICATION ====================

if __name__ == "__main__":

    registry = build_all_models()
    features = get_selected_features()

    print("=" * 65)
    print("CLASSIFICATION MODEL REGISTRY")
    print("=" * 65)

    print(f"NN device: {DEVICE}\n")

    for name, versions in registry.items():

        print(f"{name}:")
        print(f"    Baseline: {type(versions['baseline'].named_steps['classifier']).__name__}")
        print(f"    Tuned:    {type(versions['tuned'].named_steps['classifier']).__name__}")
        print(f"    Features: {len(features[name])}")
        print()

    print("Baseline models:", len(registry))
    print("Tuned models:", len(registry))
    print("Total models:", len(registry) * 2)
    print("Model registry verification: PASSED")