"""Constrained Optuna Dual Search (Model Selection + Hyperparameter Tuning, CV-Only).

Implements Combined Algorithm Selection & Hyperparameter Optimization (CASH) strictly on
``regression_v2_train.csv`` (0% held-out test access):

1. Maintains a registry dictionary ``MODEL_REGISTRY`` of **uninstantiated** model classes
   (``XGBRegressor``, ``LGBMRegressor``, ``CatBoostRegressor``,
   ``HistGradientBoostingRegressor``, ``RandomForestRegressor``) along with each model's
   preprocessing family and conditional Optuna hyperparameter search space.
2. In every Optuna trial, Optuna first picks a model key from ``MODEL_REGISTRY``, then
   samples ONLY that model's hyperparameters and instantiates ``model_cls(**params)``
   fresh inside each CV fold.
3. Enforces a scale-aware healthy generalization-gap constraint via Optuna's native
   constrained TPE sampler (``trial.set_constraint``):
       ``|Val RMSE - Train RMSE| / Val RMSE <= max_rel_gap`` (default ``0.15`` = ``15%``,
       dead-center of the textbook ``5%-25%`` balanced model band).
4. Selects the **top 3 distinct feasible models** (lowest CV Val RMSE among trials with
   relative gap ``<= 15%``) and verifies each model + their equal-weight 3-model ensemble
   on full 5-fold training CV.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVR
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.leakage.audit import run_leakage_checks  # noqa: E402
from hotel_booking.leakage.guards import (  # noqa: E402
    assert_disjoint_splits,
    booking_dates_from_features,
    checkout_dates_from_features,
    get_cv_splitter,
    near_duplicate_groups,
)
from hotel_booking.leakage.report import write_leakage_report  # noqa: E402
from hotel_booking.neural.sklearn_wrapper import NumpyMLPRegressor  # noqa: E402
from hotel_booking.regression.dataset_v2 import V2_TRAIN_PATH  # noqa: E402
from hotel_booking.regression.models_v2.cv_utils import (  # noqa: E402
    DEFAULT_CV_FOLDS,
    DEFAULT_RANDOM_STATE,
    V2_MODEL_RESULTS_DIR,
    load_v2_train_xy,
    save_cv_summary,
)
from hotel_booking.regression.models_v2.wrappers import (  # noqa: E402
    ChronologicalEarlyStoppingXGB,
    DetrendedLGBMRegressor,
    DetrendedXGBRegressor,
    LogLGBMRegressor,
    LogTrendCatBoostRegressor,
    LogTrendLGBMRegressor,
    LogTrendXGBRegressor,
    LogXGBRegressor,
    TrendResidualRegressor,
    safe_clone,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    V2_CATEGORICAL_FEATURES,
    build_preprocessor_for_contract,
    build_v2_catboost_preprocessor,
    build_v2_native_categorical_preprocessor,
    build_v2_ohe_preprocessor,
    build_v2_scaled_ohe_preprocessor,
)

DEFAULT_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "dual_search_rel15_cv.json"
DEFAULT_MAX_REL_GAP = 0.15  # Train RMSE at most 15% lower than Val RMSE (healthy 5-25% band)
DEFAULT_SEARCH_FOLDS = 5


@dataclass(frozen=True)
class ModelSpec:
    """Registry entry holding an uninstantiated estimator class and its search space."""

    name: str
    estimator_cls: type[Any]
    preprocessor_kind: str  # "native_cat", "catboost", or "ohe"
    fixed_params: dict[str, Any]
    suggest_params: Callable[[optuna.Trial], dict[str, Any]]
    seed_trial: dict[str, Any]


def _suggest_xgboost(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("xgboost__n_estimators", 350, 1400, step=50),
        "learning_rate": trial.suggest_float("xgboost__learning_rate", 0.02, 0.09, log=True),
        "max_depth": trial.suggest_int("xgboost__max_depth", 4, 7),
        "min_child_weight": trial.suggest_float("xgboost__min_child_weight", 8.0, 120.0, log=True),
        "subsample": trial.suggest_float("xgboost__subsample", 0.60, 0.90),
        "colsample_bytree": trial.suggest_float("xgboost__colsample_bytree", 0.45, 0.85),
        "reg_lambda": trial.suggest_float("xgboost__reg_lambda", 3.0, 100.0, log=True),
        "reg_alpha": trial.suggest_float("xgboost__reg_alpha", 0.1, 20.0, log=True),
        "gamma": trial.suggest_float("xgboost__gamma", 0.0, 5.0),
        "max_cat_to_onehot": trial.suggest_int("xgboost__max_cat_to_onehot", 4, 16),
        "max_cat_threshold": trial.suggest_int("xgboost__max_cat_threshold", 16, 64),
    }


def _suggest_lightgbm(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("lightgbm__n_estimators", 400, 1500, step=100),
        "learning_rate": trial.suggest_float("lightgbm__learning_rate", 0.02, 0.09, log=True),
        "num_leaves": trial.suggest_int("lightgbm__num_leaves", 20, 80),
        "max_depth": trial.suggest_int("lightgbm__max_depth", 5, 12),
        "min_child_samples": trial.suggest_int("lightgbm__min_child_samples", 20, 120),
        "subsample": trial.suggest_float("lightgbm__subsample", 0.60, 0.92),
        "colsample_bytree": trial.suggest_float("lightgbm__colsample_bytree", 0.50, 0.90),
        "reg_lambda": trial.suggest_float("lightgbm__reg_lambda", 2.0, 80.0, log=True),
        "reg_alpha": trial.suggest_float("lightgbm__reg_alpha", 0.05, 15.0, log=True),
        "path_smooth": trial.suggest_float("lightgbm__path_smooth", 0.5, 50.0, log=True),
        "cat_smooth": trial.suggest_float("lightgbm__cat_smooth", 5.0, 80.0, log=True),
        "min_data_per_group": trial.suggest_int("lightgbm__min_data_per_group", 20, 120),
        "extra_trees": trial.suggest_categorical("lightgbm__extra_trees", [False, True]),
    }


def _suggest_catboost(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "iterations": trial.suggest_int("catboost__iterations", 1000, 2000, step=200),
        "learning_rate": trial.suggest_float("catboost__learning_rate", 0.04, 0.11, log=True),
        "depth": trial.suggest_int("catboost__depth", 6, 8),
        "l2_leaf_reg": trial.suggest_float("catboost__l2_leaf_reg", 3.0, 45.0, log=True),
        "random_strength": trial.suggest_float("catboost__random_strength", 1.0, 6.0, log=True),
        "rsm": trial.suggest_float("catboost__rsm", 0.60, 0.95),
        "bagging_temperature": trial.suggest_float("catboost__bagging_temperature", 0.1, 1.2),
    }


def _suggest_hgbr(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "max_iter": trial.suggest_int("hgbr__max_iter", 250, 1200, step=50),
        "learning_rate": trial.suggest_float("hgbr__learning_rate", 0.02, 0.09, log=True),
        "max_leaf_nodes": trial.suggest_int("hgbr__max_leaf_nodes", 20, 75),
        "max_depth": trial.suggest_int("hgbr__max_depth", 6, 14),
        "min_samples_leaf": trial.suggest_int("hgbr__min_samples_leaf", 20, 120),
        "l2_regularization": trial.suggest_float("hgbr__l2_regularization", 0.5, 60.0, log=True),
        "max_features": trial.suggest_float("hgbr__max_features", 0.45, 0.90),
    }


def _suggest_random_forest(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("random_forest__n_estimators", 80, 160, step=20),
        "max_depth": trial.suggest_int("random_forest__max_depth", 10, 18),
        "min_samples_leaf": trial.suggest_int("random_forest__min_samples_leaf", 10, 50),
        "max_features": trial.suggest_float("random_forest__max_features", 0.40, 0.85),
    }


# Registry of UNINSTANTIATED model classes + their conditional <= 15% relative-gap spaces.
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "xgboost": ModelSpec(
        name="XGBRegressor (Native Cat)",
        estimator_cls=XGBRegressor,
        preprocessor_kind="native_cat",
        fixed_params={
            "enable_categorical": True,
            "tree_method": "hist",
            "random_state": DEFAULT_RANDOM_STATE,
            "n_jobs": -1,
        },
        suggest_params=_suggest_xgboost,
        seed_trial={
            "model": "xgboost",
            "xgboost__n_estimators": 1000,
            "xgboost__learning_rate": 0.03,
            "xgboost__max_depth": 6,
            "xgboost__min_child_weight": 35.0,
            "xgboost__subsample": 0.75,
            "xgboost__colsample_bytree": 0.55,
            "xgboost__reg_lambda": 30.0,
            "xgboost__reg_alpha": 3.0,
            "xgboost__gamma": 1.0,
            "xgboost__max_cat_to_onehot": 12,
            "xgboost__max_cat_threshold": 32,
        },
    ),
    "lightgbm": ModelSpec(
        name="LGBMRegressor",
        estimator_cls=LGBMRegressor,
        preprocessor_kind="native_cat",
        fixed_params={
            "subsample_freq": 1,
            "random_state": DEFAULT_RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": -1,
        },
        suggest_params=_suggest_lightgbm,
        seed_trial={
            "model": "lightgbm",
            "lightgbm__n_estimators": 700,
            "lightgbm__learning_rate": 0.0326,
            "lightgbm__num_leaves": 64,
            "lightgbm__max_depth": 10,
            "lightgbm__min_child_samples": 109,
            "lightgbm__subsample": 0.75,
            "lightgbm__colsample_bytree": 0.55,
            "lightgbm__reg_lambda": 27.8,
            "lightgbm__reg_alpha": 3.8,
            "lightgbm__path_smooth": 6.6,
            "lightgbm__cat_smooth": 42.4,
            "lightgbm__min_data_per_group": 69,
            "lightgbm__extra_trees": False,
        },
    ),
    "catboost": ModelSpec(
        name="CatBoostRegressor",
        estimator_cls=CatBoostRegressor,
        preprocessor_kind="catboost",
        fixed_params={
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "border_count": 128,
            "random_seed": DEFAULT_RANDOM_STATE,
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
        },
        suggest_params=_suggest_catboost,
        seed_trial={
            "model": "catboost",
            "catboost__iterations": 1600,
            "catboost__learning_rate": 0.065,
            "catboost__depth": 7,
            "catboost__l2_leaf_reg": 12.0,
            "catboost__random_strength": 2.5,
            "catboost__rsm": 0.80,
            "catboost__bagging_temperature": 0.5,
        },
    ),
    "hgbr": ModelSpec(
        name="HistGradientBoostingRegressor",
        estimator_cls=HistGradientBoostingRegressor,
        preprocessor_kind="native_cat",
        fixed_params={
            "categorical_features": "from_dtype",
            "random_state": DEFAULT_RANDOM_STATE,
        },
        suggest_params=_suggest_hgbr,
        seed_trial={
            "model": "hgbr",
            "hgbr__max_iter": 1100,
            "hgbr__learning_rate": 0.0494,
            "hgbr__max_leaf_nodes": 59,
            "hgbr__max_depth": 6,
            "hgbr__min_samples_leaf": 117,
            "hgbr__l2_regularization": 26.9,
            "hgbr__max_features": 0.55,
        },
    ),
    "random_forest": ModelSpec(
        name="RandomForestRegressor",
        estimator_cls=RandomForestRegressor,
        preprocessor_kind="ohe",
        fixed_params={
            "random_state": DEFAULT_RANDOM_STATE,
            "n_jobs": -1,
        },
        suggest_params=_suggest_random_forest,
        seed_trial={
            "model": "random_forest",
            "random_forest__n_estimators": 140,
            "random_forest__max_depth": 16,
            "random_forest__min_samples_leaf": 10,
            "random_forest__max_features": 0.84,
        },
    ),
}


def _suggest_lasso(trial: optuna.Trial) -> dict[str, Any]:
    return {"alpha": trial.suggest_float("lasso__alpha", 1e-3, 10.0, log=True)}


def _suggest_elastic_net(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("elastic_net__alpha", 1e-3, 10.0, log=True),
        "l1_ratio": trial.suggest_float("elastic_net__l1_ratio", 0.1, 0.9),
    }


def _suggest_linear_svr(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "C": trial.suggest_float("linear_svr__C", 0.01, 20.0, log=True),
        "epsilon": trial.suggest_float("linear_svr__epsilon", 0.0, 1.0),
    }


def _suggest_huber(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("huber__alpha", 0.1, 50.0, log=True),
        "epsilon": trial.suggest_float("huber__epsilon", 1.1, 2.0),
    }


def _suggest_mlp_sklearn(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("mlp_sklearn__alpha", 1e-5, 1e-1, log=True),
        "learning_rate_init": trial.suggest_float(
            "mlp_sklearn__learning_rate_init", 3e-4, 5e-3, log=True
        ),
    }


def _suggest_mlp_numpy(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "dropout": trial.suggest_float("mlp_numpy__dropout", 0.0, 0.25),
        "weight_decay": trial.suggest_float("mlp_numpy__weight_decay", 1e-5, 1e-2, log=True),
        "lr": trial.suggest_float("mlp_numpy__lr", 3e-4, 3e-3, log=True),
    }


def _suggest_trend_residual(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("trend_residual__alpha", 0.5, 50.0, log=True),
        "learning_rate": trial.suggest_float(
            "trend_residual__learning_rate", 0.02, 0.12, log=True
        ),
        "max_leaf_nodes": trial.suggest_int("trend_residual__max_leaf_nodes", 15, 63),
    }


def _suggest_log_xgb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "calib_mode": trial.suggest_categorical("log_xgb__calib_mode", ["duan", "l1_calib"]),
        "n_estimators": trial.suggest_int("log_xgb__n_estimators", 200, 600, step=100),
        "learning_rate": trial.suggest_float("log_xgb__learning_rate", 0.02, 0.08, log=True),
        "max_depth": trial.suggest_int("log_xgb__max_depth", 4, 7),
    }


def _suggest_log_lgbm(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "calib_mode": trial.suggest_categorical("log_lgbm__calib_mode", ["duan", "l1_calib"]),
        "n_estimators": trial.suggest_int("log_lgbm__n_estimators", 200, 600, step=100),
        "learning_rate": trial.suggest_float("log_lgbm__learning_rate", 0.02, 0.08, log=True),
        "num_leaves": trial.suggest_int("log_lgbm__num_leaves", 20, 64),
    }


def _suggest_detrended_xgb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "huber_alpha": trial.suggest_float("detrended_xgb__huber_alpha", 1.0, 25.0, log=True),
        "n_estimators": trial.suggest_int("detrended_xgb__n_estimators", 200, 600, step=100),
        "learning_rate": trial.suggest_float(
            "detrended_xgb__learning_rate", 0.02, 0.08, log=True
        ),
        "max_depth": trial.suggest_int("detrended_xgb__max_depth", 4, 7),
    }


def _suggest_detrended_lgbm(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "huber_alpha": trial.suggest_float("detrended_lgbm__huber_alpha", 1.0, 25.0, log=True),
        "n_estimators": trial.suggest_int("detrended_lgbm__n_estimators", 200, 600, step=100),
        "learning_rate": trial.suggest_float(
            "detrended_lgbm__learning_rate", 0.02, 0.08, log=True
        ),
        "num_leaves": trial.suggest_int("detrended_lgbm__num_leaves", 20, 64),
    }


def _suggest_log_trend_xgb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "trend_alpha": trial.suggest_float("log_trend_xgb__trend_alpha", 0.5, 25.0, log=True),
        "n_estimators": trial.suggest_int("log_trend_xgb__n_estimators", 200, 600, step=100),
        "learning_rate": trial.suggest_float(
            "log_trend_xgb__learning_rate", 0.02, 0.08, log=True
        ),
        "max_depth": trial.suggest_int("log_trend_xgb__max_depth", 4, 7),
    }


def _suggest_log_trend_lgbm(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "trend_alpha": trial.suggest_float("log_trend_lgbm__trend_alpha", 0.5, 25.0, log=True),
        "n_estimators": trial.suggest_int("log_trend_lgbm__n_estimators", 200, 600, step=100),
        "learning_rate": trial.suggest_float(
            "log_trend_lgbm__learning_rate", 0.02, 0.08, log=True
        ),
        "num_leaves": trial.suggest_int("log_trend_lgbm__num_leaves", 20, 64),
    }


def _suggest_log_trend_cb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "trend_alpha": trial.suggest_float(
            "log_trend_catboost__trend_alpha", 0.5, 25.0, log=True
        ),
        "iterations": trial.suggest_int("log_trend_catboost__iterations", 200, 600, step=100),
        "learning_rate": trial.suggest_float(
            "log_trend_catboost__learning_rate", 0.03, 0.10, log=True
        ),
        "depth": trial.suggest_int("log_trend_catboost__depth", 5, 8),
    }


def _suggest_chrono_es_xgb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float(
            "chrono_es_xgb__learning_rate", 0.02, 0.08, log=True
        ),
        "max_depth": trial.suggest_int("chrono_es_xgb__max_depth", 4, 7),
        "min_child_weight": trial.suggest_float(
            "chrono_es_xgb__min_child_weight", 5.0, 50.0, log=True
        ),
    }


# Opt-in extended registry keeping original MODEL_REGISTRY 5 keys unchanged by default.
EXTENDED_MODEL_REGISTRY: dict[str, ModelSpec] = {
    "lasso": ModelSpec(
        name="Lasso",
        estimator_cls=Lasso,
        preprocessor_kind="scaled_ohe",
        fixed_params={"max_iter": 5000, "random_state": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_lasso,
        seed_trial={"model": "lasso", "lasso__alpha": 0.1},
    ),
    "elastic_net": ModelSpec(
        name="ElasticNet",
        estimator_cls=ElasticNet,
        preprocessor_kind="scaled_ohe",
        fixed_params={"max_iter": 5000, "random_state": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_elastic_net,
        seed_trial={
            "model": "elastic_net",
            "elastic_net__alpha": 0.1,
            "elastic_net__l1_ratio": 0.5,
        },
    ),
    "linear_svr": ModelSpec(
        name="LinearSVR",
        estimator_cls=LinearSVR,
        preprocessor_kind="scaled_ohe",
        fixed_params={"max_iter": 5000, "random_state": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_linear_svr,
        seed_trial={"model": "linear_svr", "linear_svr__C": 1.0, "linear_svr__epsilon": 0.1},
    ),
    "huber": ModelSpec(
        name="HuberRegressor",
        estimator_cls=HuberRegressor,
        preprocessor_kind="scaled_ohe",
        fixed_params={"alpha": 1.0, "max_iter": 2000},
        suggest_params=_suggest_huber,
        seed_trial={"model": "huber", "huber__alpha": 10.0, "huber__epsilon": 1.35},
    ),
    "mlp_sklearn": ModelSpec(
        name="MLPRegressor (sklearn)",
        estimator_cls=MLPRegressor,
        preprocessor_kind="scaled_ohe",
        fixed_params={
            "hidden_layer_sizes": (64, 32),
            "max_iter": 150,
            "early_stopping": True,
            "n_iter_no_change": 8,
            "random_state": DEFAULT_RANDOM_STATE,
        },
        suggest_params=_suggest_mlp_sklearn,
        seed_trial={
            "model": "mlp_sklearn",
            "mlp_sklearn__alpha": 1e-3,
            "mlp_sklearn__learning_rate_init": 1e-3,
        },
    ),
    "mlp_numpy": ModelSpec(
        name="NumpyMLPRegressor",
        estimator_cls=NumpyMLPRegressor,
        preprocessor_kind="scaled_ohe",
        fixed_params={
            "hidden": (64, 32),
            "epochs": 60,
            "patience": 10,
            "seed": DEFAULT_RANDOM_STATE,
        },
        suggest_params=_suggest_mlp_numpy,
        seed_trial={
            "model": "mlp_numpy",
            "mlp_numpy__dropout": 0.1,
            "mlp_numpy__weight_decay": 1e-4,
            "mlp_numpy__lr": 1e-3,
        },
    ),
    "trend_residual": ModelSpec(
        name="TrendResidualRegressor",
        estimator_cls=TrendResidualRegressor,
        preprocessor_kind="scaled_ohe",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_trend_residual,
        seed_trial={
            "model": "trend_residual",
            "trend_residual__alpha": 10.0,
            "trend_residual__learning_rate": 0.05,
            "trend_residual__max_leaf_nodes": 31,
        },
    ),
    "log_xgb": ModelSpec(
        name="LogXGBRegressor",
        estimator_cls=LogXGBRegressor,
        preprocessor_kind="native_cat",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_log_xgb,
        seed_trial={
            "model": "log_xgb",
            "log_xgb__calib_mode": "duan",
            "log_xgb__n_estimators": 300,
            "log_xgb__learning_rate": 0.04,
            "log_xgb__max_depth": 6,
        },
    ),
    "log_lgbm": ModelSpec(
        name="LogLGBMRegressor",
        estimator_cls=LogLGBMRegressor,
        preprocessor_kind="native_cat",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_log_lgbm,
        seed_trial={
            "model": "log_lgbm",
            "log_lgbm__calib_mode": "duan",
            "log_lgbm__n_estimators": 300,
            "log_lgbm__learning_rate": 0.04,
            "log_lgbm__num_leaves": 45,
        },
    ),
    "detrended_xgb": ModelSpec(
        name="DetrendedXGBRegressor",
        estimator_cls=DetrendedXGBRegressor,
        preprocessor_kind="raw_wrapper",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_detrended_xgb,
        seed_trial={
            "model": "detrended_xgb",
            "detrended_xgb__huber_alpha": 10.0,
            "detrended_xgb__n_estimators": 300,
            "detrended_xgb__learning_rate": 0.04,
            "detrended_xgb__max_depth": 6,
        },
    ),
    "detrended_lgbm": ModelSpec(
        name="DetrendedLGBMRegressor",
        estimator_cls=DetrendedLGBMRegressor,
        preprocessor_kind="raw_wrapper",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_detrended_lgbm,
        seed_trial={
            "model": "detrended_lgbm",
            "detrended_lgbm__huber_alpha": 10.0,
            "detrended_lgbm__n_estimators": 300,
            "detrended_lgbm__learning_rate": 0.04,
            "detrended_lgbm__num_leaves": 31,
        },
    ),
    "log_trend_xgb": ModelSpec(
        name="LogTrendXGBRegressor",
        estimator_cls=LogTrendXGBRegressor,
        preprocessor_kind="raw_wrapper",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_log_trend_xgb,
        seed_trial={
            "model": "log_trend_xgb",
            "log_trend_xgb__trend_alpha": 5.0,
            "log_trend_xgb__n_estimators": 300,
            "log_trend_xgb__learning_rate": 0.04,
            "log_trend_xgb__max_depth": 6,
        },
    ),
    "log_trend_lgbm": ModelSpec(
        name="LogTrendLGBMRegressor",
        estimator_cls=LogTrendLGBMRegressor,
        preprocessor_kind="raw_wrapper",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_log_trend_lgbm,
        seed_trial={
            "model": "log_trend_lgbm",
            "log_trend_lgbm__trend_alpha": 5.0,
            "log_trend_lgbm__n_estimators": 300,
            "log_trend_lgbm__learning_rate": 0.04,
            "log_trend_lgbm__num_leaves": 45,
        },
    ),
    "log_trend_catboost": ModelSpec(
        name="LogTrendCatBoostRegressor",
        estimator_cls=LogTrendCatBoostRegressor,
        preprocessor_kind="raw_wrapper",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_log_trend_cb,
        seed_trial={
            "model": "log_trend_catboost",
            "log_trend_catboost__trend_alpha": 5.0,
            "log_trend_catboost__iterations": 300,
            "log_trend_catboost__learning_rate": 0.05,
            "log_trend_catboost__depth": 6,
        },
    ),
    "chrono_es_xgb": ModelSpec(
        name="ChronologicalEarlyStoppingXGB",
        estimator_cls=ChronologicalEarlyStoppingXGB,
        preprocessor_kind="raw_wrapper",
        fixed_params={"seed": DEFAULT_RANDOM_STATE},
        suggest_params=_suggest_chrono_es_xgb,
        seed_trial={
            "model": "chrono_es_xgb",
            "chrono_es_xgb__learning_rate": 0.04,
            "chrono_es_xgb__max_depth": 5,
            "chrono_es_xgb__min_child_weight": 20.0,
        },
    ),
}


def get_model_registry(*, include_extended: bool = False) -> dict[str, ModelSpec]:
    """Return base 5-model registry by default, or merged base + extended registry."""
    if not include_extended:
        return dict(MODEL_REGISTRY)
    return {**MODEL_REGISTRY, **EXTENDED_MODEL_REGISTRY}


class _DynamicCatBoostFit(RegressorMixin, BaseEstimator):
    """Dynamic categorical-column detector for CatBoost under flexible contracts."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: Any) -> _DynamicCatBoostFit:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cat_cols = [
            c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])
        ]
        inst = safe_clone(self.estimator)
        inst.set_params(cat_features=cat_cols)
        self.estimator_ = inst.fit(frame, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return np.asarray(self.estimator_.predict(frame), dtype="float64")


def build_pipeline_from_registry(
    model_key: str,
    tuned_params: dict[str, Any] | None = None,
    *,
    registry: dict[str, ModelSpec] | None = None,
    feature_contract: str = "v2",
) -> Pipeline:
    """Instantiate a fresh (preprocessor + estimator) Pipeline from ``MODEL_REGISTRY``."""
    resolved_reg = registry if registry is not None else get_model_registry(include_extended=True)
    spec = resolved_reg[model_key]
    merged_params = {**spec.fixed_params, **(tuned_params or {})}

    if spec.preprocessor_kind == "raw_wrapper":
        if feature_contract == "source":
            merged_params.setdefault("feature_contract", "source")
        est = spec.estimator_cls(**merged_params)
        return Pipeline([("model", est)])

    if spec.preprocessor_kind == "native_cat":
        prep = (
            build_v2_native_categorical_preprocessor()
            if feature_contract == "v2"
            else build_preprocessor_for_contract("native_cat", feature_contract="source")
        )
        est = spec.estimator_cls(**merged_params)
    elif spec.preprocessor_kind == "catboost":
        if feature_contract == "v2":
            prep = build_v2_catboost_preprocessor()
            est = spec.estimator_cls(
                **merged_params, cat_features=list(V2_CATEGORICAL_FEATURES)
            )
        else:
            prep = build_preprocessor_for_contract("catboost", feature_contract="source")
            est = _DynamicCatBoostFit(spec.estimator_cls(**merged_params))
    elif spec.preprocessor_kind == "ohe":
        prep = (
            build_v2_ohe_preprocessor(min_frequency=10)
            if feature_contract == "v2"
            else build_preprocessor_for_contract("ohe", feature_contract="source")
        )
        est = spec.estimator_cls(**merged_params)
    elif spec.preprocessor_kind == "scaled_ohe":
        prep = (
            build_v2_scaled_ohe_preprocessor(min_frequency=10)
            if feature_contract == "v2"
            else build_preprocessor_for_contract("scaled_ohe", feature_contract="source")
        )
        est = spec.estimator_cls(**merged_params)
    else:
        raise ValueError(f"Unknown preprocessor_kind: {spec.preprocessor_kind!r}")
    return Pipeline([("preprocessor", prep), ("model", est)])


def _resolve_cv_folds(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
    random_state: int,
    cv_mode: str,
    grouping_mode: str,
    min_train_checkout_days: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = near_duplicate_groups(X, grouping_mode=grouping_mode)
    if cv_mode == "forward_chaining":
        book_dates = booking_dates_from_features(X)
        chk_dates = checkout_dates_from_features(X)
        splitter = get_cv_splitter(
            "forward_chaining",
            n_splits=n_splits,
            dates=book_dates,
            checkout_dates=chk_dates,
            min_train_checkout_days=min_train_checkout_days,
            seed=random_state,
        )
        folds = list(splitter.split(X, y, groups))
    elif cv_mode == "group_kfold":
        k_eff = min(n_splits, max(2, int(len(np.unique(groups)))))
        splitter = get_cv_splitter("group_kfold", n_splits=k_eff, seed=random_state)
        folds = list(splitter.split(X, y, groups))
    else:
        splitter = get_cv_splitter("kfold", n_splits=n_splits, seed=random_state)
        folds = list(splitter.split(X))

    if cv_mode in ("group_kfold", "forward_chaining"):
        for tr_idx, val_idx in folds:
            assert_disjoint_splits(
                groups[tr_idx],
                groups[val_idx],
                label_a="cv_search_train",
                label_b="cv_search_val",
            )
    return folds


def _precompute_all_fold_views(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
    random_state: int,
    active_keys: list[str],
    registry: dict[str, ModelSpec] | None = None,
    cv_mode: str = "kfold",
    grouping_mode: str = "v2",
    feature_contract: str = "v2",
    min_train_checkout_days: int = 365,
) -> tuple[
    dict[str, list[tuple[Any, Any, Any, np.ndarray]]],
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Fit each needed preprocessor family strictly inside each CV training fold once."""
    resolved_reg = registry if registry is not None else get_model_registry(include_extended=True)
    needed_kinds = {resolved_reg[k].preprocessor_kind for k in active_keys}
    folds = _resolve_cv_folds(
        X,
        y,
        n_splits=n_splits,
        random_state=random_state,
        cv_mode=cv_mode,
        grouping_mode=grouping_mode,
        min_train_checkout_days=min_train_checkout_days,
    )
    y_arr = y.to_numpy(dtype=float)

    views: dict[str, list[tuple[Any, Any, Any, np.ndarray]]] = {
        kind: [] for kind in needed_kinds
    }
    for tr_idx, val_idx in folds:
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_arr[tr_idx], y_arr[val_idx]

        if "native_cat" in needed_kinds:
            prep = build_preprocessor_for_contract("native_cat", feature_contract=feature_contract)
            prep.fit(X_tr)
            X_tr_ready = prep.transform(X_tr)
            X_val_ready = prep.transform(X_val)
            views["native_cat"].append((X_tr_ready, y_tr, X_val_ready, y_val))
        if "catboost" in needed_kinds:
            prep = build_preprocessor_for_contract("catboost", feature_contract=feature_contract)
            prep.fit(X_tr)
            X_tr_ready = prep.transform(X_tr)
            X_val_ready = prep.transform(X_val)
            cb_cats = (
                list(V2_CATEGORICAL_FEATURES)
                if feature_contract == "v2"
                else list(getattr(prep, "cat_cols_", V2_CATEGORICAL_FEATURES))
            )
            tr_pool = Pool(X_tr_ready, y_tr, cat_features=cb_cats)
            val_pool = Pool(X_val_ready, cat_features=cb_cats)
            views["catboost"].append((tr_pool, y_tr, val_pool, y_val))
        if "ohe" in needed_kinds:
            prep = build_preprocessor_for_contract(
                "ohe", feature_contract=feature_contract, min_frequency=10
            )
            prep.fit(X_tr)
            X_tr_ready = prep.transform(X_tr)
            X_val_ready = prep.transform(X_val)
            views["ohe"].append((X_tr_ready, y_tr, X_val_ready, y_val))
        if "scaled_ohe" in needed_kinds:
            prep = build_preprocessor_for_contract(
                "scaled_ohe", feature_contract=feature_contract, min_frequency=10
            )
            prep.fit(X_tr)
            X_tr_ready = prep.transform(X_tr)
            X_val_ready = prep.transform(X_val)
            views["scaled_ohe"].append((X_tr_ready, y_tr, X_val_ready, y_val))
        if "raw_wrapper" in needed_kinds:
            views["raw_wrapper"].append((X_tr, y_tr, X_val, y_val))
    return views, folds


def select_top_distinct_feasible_models(
    trials: list[optuna.trial.FrozenTrial],
    *,
    top_k: int = 3,
    registry: dict[str, ModelSpec] | None = None,
    primary_metric: str = "rmse",
) -> list[dict[str, Any]]:
    """Return the best feasible trial for each distinct model family, ordered by Val RMSE."""
    resolved_reg = registry if registry is not None else get_model_registry(include_extended=True)
    score_attr = "val_mae" if primary_metric == "mae" else "val_rmse"
    best_per_model: dict[str, dict[str, Any]] = {}
    for t in trials:
        # Ignore unfinished trials and trials that break the gap constraint.
        if t.state != optuna.trial.TrialState.COMPLETE or not t.user_attrs.get("feasible", False):
            continue
        model_key = str(t.user_attrs["model_key"])
        val_rmse = float(t.user_attrs["val_rmse"])
        val_score = float(t.user_attrs.get(score_attr, val_rmse))
        prev = best_per_model.get(model_key)
        prev_cmp = prev.get("_primary_score", prev["search_val_rmse"]) if prev else float("inf")
        if prev is None or val_score < prev_cmp:
            spec = resolved_reg.get(model_key)
            best_per_model[model_key] = {
                "model_key": model_key,
                "model_name": spec.name if spec is not None else model_key,
                "trial_number": t.number,
                "search_train_rmse": round(float(t.user_attrs["train_rmse"]), 4),
                "search_val_rmse": round(val_rmse, 4),
                "search_val_mae": round(
                    float(t.user_attrs.get("val_mae", val_rmse)), 4
                ),
                "search_gap": round(float(t.user_attrs["gap"]), 4),
                "search_rel_gap_pct": round(float(t.user_attrs["rel_gap_pct"]), 2),
                "params": dict(t.user_attrs["estimator_params"]),
                "_primary_score": val_score,
            }
    ranked = sorted(best_per_model.values(), key=lambda item: item["_primary_score"])
    for item in ranked:
        item.pop("_primary_score", None)
    return ranked[:top_k]


def _verify_top_models_and_ensemble_5fold(
    top_models: list[dict[str, Any]],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_rel_gap: float = DEFAULT_MAX_REL_GAP,
    registry: dict[str, ModelSpec] | None = None,
    cv_mode: str = "kfold",
    grouping_mode: str = "v2",
    feature_contract: str = "v2",
    min_train_checkout_days: int = 365,
) -> dict[str, Any]:
    """Evaluate top feasible models + their equal-weight ensemble on full 5-fold CV."""
    if not top_models:
        return {"individual_models": {}, "equal_ensemble": None}

    resolved_reg = registry if registry is not None else get_model_registry(include_extended=True)
    splits = _resolve_cv_folds(
        X,
        y,
        n_splits=n_splits,
        random_state=random_state,
        cv_mode=cv_mode,
        grouping_mode=grouping_mode,
        min_train_checkout_days=min_train_checkout_days,
    )
    y_arr = y.to_numpy(dtype=float)

    tr_rmses: dict[str, list[float]] = {m["model_key"]: [] for m in top_models}
    val_rmses: dict[str, list[float]] = {m["model_key"]: [] for m in top_models}
    val_maes: dict[str, list[float]] = {m["model_key"]: [] for m in top_models}
    val_r2s: dict[str, list[float]] = {m["model_key"]: [] for m in top_models}

    ens_tr_rmses: list[float] = []
    ens_val_rmses: list[float] = []
    ens_val_maes: list[float] = []
    ens_val_r2s: list[float] = []

    for fold_num, (tr_idx, val_idx) in enumerate(splits, start=1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_val = X.iloc[val_idx]
        y_tr_arr, y_val_arr = y_arr[tr_idx], y_arr[val_idx]

        fold_tr_preds: list[np.ndarray] = []
        fold_val_preds: list[np.ndarray] = []
        for entry in top_models:
            key = entry["model_key"]
            pipe = build_pipeline_from_registry(
                key,
                entry["params"],
                registry=resolved_reg,
                feature_contract=feature_contract,
            )
            pipe.fit(X_tr, y_tr)
            p_tr = np.asarray(pipe.predict(X_tr), dtype=float)
            p_val = np.asarray(pipe.predict(X_val), dtype=float)
            fold_tr_preds.append(p_tr)
            fold_val_preds.append(p_val)

            tr_rmses[key].append(float(root_mean_squared_error(y_tr_arr, p_tr)))
            val_rmses[key].append(float(root_mean_squared_error(y_val_arr, p_val)))
            val_maes[key].append(float(mean_absolute_error(y_val_arr, p_val)))
            val_r2s[key].append(float(r2_score(y_val_arr, p_val)))

        ens_tr = np.mean(np.column_stack(fold_tr_preds), axis=1)
        ens_val = np.mean(np.column_stack(fold_val_preds), axis=1)
        ens_tr_rmses.append(float(root_mean_squared_error(y_tr_arr, ens_tr)))
        ens_val_rmses.append(float(root_mean_squared_error(y_val_arr, ens_val)))
        ens_val_maes.append(float(mean_absolute_error(y_val_arr, ens_val)))
        ens_val_r2s.append(float(r2_score(y_val_arr, ens_val)))
        ens_fold_rel = (ens_val_rmses[-1] - ens_tr_rmses[-1]) / max(ens_val_rmses[-1], 1e-9)
        print(
            f"  5-Fold Verify {fold_num}/{len(splits)} | "
            + " | ".join(
                f"{m['model_key']}={val_rmses[m['model_key']][-1]:.4f}" for m in top_models
            )
            + f" | Ensemble={ens_val_rmses[-1]:.4f} (rel_gap={ens_fold_rel * 100:+.1f}%)",
            flush=True,
        )

    eff_splits = max(len(splits), 1)
    indiv_summary: dict[str, Any] = {}
    for entry in top_models:
        k = entry["model_key"]
        tr_mean = float(np.mean(tr_rmses[k]))
        va_mean = float(np.mean(val_rmses[k]))
        gap = va_mean - tr_mean
        rel_gap = gap / max(va_mean, 1e-9)
        indiv_summary[k] = {
            "model_name": entry["model_name"],
            "params": entry["params"],
            "train_rmse_mean": round(tr_mean, 4),
            "val_rmse_mean": round(va_mean, 4),
            "val_rmse_std": round(
                float(np.std(val_rmses[k], ddof=1)) if eff_splits > 1 else 0.0, 4
            ),
            "gap_val_minus_train": round(gap, 4),
            "rel_gap_pct": round(rel_gap * 100.0, 2),
            "meets_gap_constraint": bool(abs(rel_gap) <= max_rel_gap),
            "val_mae_mean": round(float(np.mean(val_maes[k])), 4),
            "val_r2_mean": round(float(np.mean(val_r2s[k])), 4),
            "fold_val_rmse": [round(v, 4) for v in val_rmses[k]],
        }

    ens_tr_mean = float(np.mean(ens_tr_rmses))
    ens_val_mean = float(np.mean(ens_val_rmses))
    ens_gap = ens_val_mean - ens_tr_mean
    ens_rel_gap = ens_gap / max(ens_val_mean, 1e-9)
    ensemble_summary = {
        "member_models": [m["model_key"] for m in top_models],
        "weights": "equal",
        "train_rmse_mean": round(ens_tr_mean, 4),
        "val_rmse_mean": round(ens_val_mean, 4),
        "val_rmse_std": round(
            float(np.std(ens_val_rmses, ddof=1)) if eff_splits > 1 else 0.0, 4
        ),
        "gap_val_minus_train": round(ens_gap, 4),
        "rel_gap_pct": round(ens_rel_gap * 100.0, 2),
        "meets_gap_constraint": bool(abs(ens_rel_gap) <= max_rel_gap),
        "val_mae_mean": round(float(np.mean(ens_val_maes)), 4),
        "val_r2_mean": round(float(np.mean(ens_val_r2s)), 4),
        "fold_val_rmse": [round(v, 4) for v in ens_val_rmses],
    }
    return {"individual_models": indiv_summary, "equal_ensemble": ensemble_summary}


def run_dual_model_search_cv(
    train_path: Path = V2_TRAIN_PATH,
    *,
    model_keys: list[str] | None = None,
    n_trials: int = 60,
    search_splits: int = DEFAULT_SEARCH_FOLDS,
    verify_splits: int = DEFAULT_CV_FOLDS,
    max_rel_gap: float = DEFAULT_MAX_REL_GAP,
    top_k: int = 3,
    random_state: int = DEFAULT_RANDOM_STATE,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
    include_extended: bool = False,
    cv_mode: str = "kfold",
    grouping_mode: str = "v2",
    feature_contract: str = "v2",
    primary_metric: str = "rmse",
    leakage_mode: str = "warn",
    leakage_report_dir: Path | None = None,
    min_train_checkout_days: int = 365,
) -> dict[str, Any]:
    """Run constrained dual search (model + hyperparameters, |Val - Train| / Val <= max_rel_gap)."""
    if primary_metric not in ("rmse", "mae"):
        raise ValueError(
            f"Unsupported primary_metric {primary_metric!r}; expected 'rmse' or 'mae'."
        )

    t0 = time.perf_counter()
    full_registry = get_model_registry(include_extended=True)
    default_registry = get_model_registry(include_extended=include_extended)
    active_keys = list(default_registry.keys() if model_keys is None else model_keys)
    unknown = [k for k in active_keys if k not in full_registry]
    if unknown:
        raise ValueError(f"Unknown model keys in model_keys: {unknown}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y = load_v2_train_xy(train_path)
    fold_views, search_folds = _precompute_all_fold_views(
        X,
        y,
        n_splits=search_splits,
        random_state=random_state,
        active_keys=active_keys,
        registry=full_registry,
        cv_mode=cv_mode,
        grouping_mode=grouping_mode,
        feature_contract=feature_contract,
        min_train_checkout_days=min_train_checkout_days,
    )

    leakage_audit = run_leakage_checks(
        X,
        X.iloc[:0],
        y,
        None,
        folds=search_folds,
        feature_contract=feature_contract,
        split_mode="source" if cv_mode == "forward_chaining" else "v2",
        grouping_mode=grouping_mode,
        cv_mode=cv_mode,
        enforce_mode=leakage_mode,
        check_untrimmed_test=False,
    )
    if leakage_report_dir is not None:
        write_leakage_report(leakage_audit, leakage_report_dir)

    def objective(trial: optuna.Trial) -> float:
        model_key = trial.suggest_categorical("model", active_keys)
        spec = full_registry[model_key]
        sampled = spec.suggest_params(trial)
        merged = {**spec.fixed_params, **sampled}
        if spec.preprocessor_kind == "raw_wrapper" and feature_contract == "source":
            merged.setdefault("feature_contract", "source")

        tr_scores: list[float] = []
        val_scores: list[float] = []
        tr_maes: list[float] = []
        val_maes: list[float] = []
        for X_tr_f, y_tr_f, X_val_f, y_val_f in fold_views[spec.preprocessor_kind]:
            est = spec.estimator_cls(**merged)
            if spec.preprocessor_kind == "catboost":
                est.fit(X_tr_f)
                p_tr = np.asarray(est.predict(X_tr_f), dtype=float)
                p_val = np.asarray(est.predict(X_val_f), dtype=float)
            else:
                est.fit(X_tr_f, y_tr_f)
                p_tr = np.asarray(est.predict(X_tr_f), dtype=float)
                p_val = np.asarray(est.predict(X_val_f), dtype=float)
            tr_scores.append(float(root_mean_squared_error(y_tr_f, p_tr)))
            val_scores.append(float(root_mean_squared_error(y_val_f, p_val)))
            tr_maes.append(float(mean_absolute_error(y_tr_f, p_tr)))
            val_maes.append(float(mean_absolute_error(y_val_f, p_val)))

        tr_mean = float(np.mean(tr_scores))
        val_mean = float(np.mean(val_scores))
        tr_mae_mean = float(np.mean(tr_maes))
        val_mae_mean = float(np.mean(val_maes))

        if primary_metric == "mae":
            gap = val_mae_mean - tr_mae_mean
            rel_gap = gap / max(val_mae_mean, 1e-9)
            objective_val = val_mae_mean
        else:
            gap = val_mean - tr_mean
            rel_gap = gap / max(val_mean, 1e-9)
            objective_val = val_mean

        violation = abs(rel_gap) - float(max_rel_gap)
        feasible = bool(violation <= 0.0)

        trial.set_user_attr("model_key", model_key)
        trial.set_user_attr("estimator_params", sampled)
        trial.set_user_attr("train_rmse", tr_mean)
        trial.set_user_attr("val_rmse", val_mean)
        trial.set_user_attr("train_mae", tr_mae_mean)
        trial.set_user_attr("val_mae", val_mae_mean)
        trial.set_user_attr("gap", gap)
        trial.set_user_attr("rel_gap_pct", rel_gap * 100.0)
        trial.set_user_attr("gap_violation", violation)
        trial.set_user_attr("feasible", feasible)
        trial.set_constraint(0, violation)
        return objective_val

    study = optuna.create_study(
        study_name="v2_dual_model_search_rel15_constrained",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )

    # Enqueue 1 well-regularized seed trial per model so every family starts explored.
    for key in active_keys[:n_trials]:
        study.enqueue_trial(dict(full_registry[key].seed_trial))

    def _log_trial(study_obj: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        del study_obj
        if trial.state == optuna.trial.TrialState.COMPLETE:
            tag = "OK  " if trial.user_attrs["feasible"] else "OVER"
            print(
                f"  Trial {trial.number:2d}/{n_trials} [{tag}] "
                f"model={trial.user_attrs['model_key']:13s} | "
                f"Train={trial.user_attrs['train_rmse']:.4f} | "
                f"Val={trial.user_attrs['val_rmse']:.4f} | "
                f"Gap={trial.user_attrs['gap']:+.4f} "
                f"({trial.user_attrs['rel_gap_pct']:+.1f}%)",
                flush=True,
            )

    study.optimize(objective, n_trials=n_trials, callbacks=[_log_trial])

    all_feasible_ranked = select_top_distinct_feasible_models(
        study.trials,
        top_k=len(active_keys),
        registry=full_registry,
        primary_metric=primary_metric,
    )
    top_models = all_feasible_ranked[:top_k]

    per_model_counts = {
        k: {
            "total_trials": sum(1 for t in study.trials if t.user_attrs.get("model_key") == k),
            "feasible_trials": sum(
                1
                for t in study.trials
                if t.user_attrs.get("model_key") == k and t.user_attrs.get("feasible", False)
            ),
        }
        for k in active_keys
    }

    verified = _verify_top_models_and_ensemble_5fold(
        top_models,
        X,
        y,
        n_splits=verify_splits,
        random_state=random_state,
        max_rel_gap=max_rel_gap,
        registry=full_registry,
        cv_mode=cv_mode,
        grouping_mode=grouping_mode,
        feature_contract=feature_contract,
        min_train_checkout_days=min_train_checkout_days,
    )

    report: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "dual_model_search_rel15_constrained_cv",
        "protocol": {
            "n_train_rows": len(X),
            "test_set_accessed": False,
            "model_registry": {k: full_registry[k].name for k in active_keys},
            "include_extended": include_extended,
            "cv_mode": cv_mode,
            "grouping_mode": grouping_mode,
            "feature_contract": feature_contract,
            "primary_metric": primary_metric,
            "n_trials": n_trials,
            "search_splits": search_splits,
            "verify_splits": verify_splits,
            "max_rel_gap": max_rel_gap,
            "random_state": random_state,
        },
        "search_summary": {
            "total_feasible_trials": sum(
                1 for t in study.trials if t.user_attrs.get("feasible", False)
            ),
            "per_model_trial_counts": per_model_counts,
            "best_feasible_per_model": all_feasible_ranked,
        },
        "top_selected_models": top_models,
        "verified_5fold_cv": verified,
        "leakage_audit": leakage_audit,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    if output_path is not None:
        save_cv_summary(report, output_path)
    return report


def main() -> None:
    report = run_dual_model_search_cv()
    pct = int(round(report["protocol"]["max_rel_gap"] * 100))
    print(
        f"\n=== Constrained Dual Search Complete (|Val - Train| / Val <= {pct}%, 0% Test) ===",
        flush=True,
    )
    print(
        f"Feasible trials: {report['search_summary']['total_feasible_trials']}/"
        f"{report['protocol']['n_trials']}",
        flush=True,
    )
    print("\nBest feasible trial per model family:", flush=True)
    for item in report["search_summary"]["best_feasible_per_model"]:
        print(
            f"  {item['model_key']:13s} | Train={item['search_train_rmse']:.4f} "
            f"| Val={item['search_val_rmse']:.4f} | Gap={item['search_gap']:+.4f} "
            f"({item['search_rel_gap_pct']:+.1f}%) (Trial #{item['trial_number']})",
            flush=True,
        )
    v5 = report["verified_5fold_cv"]
    print("\nTop 3 Models + Ensemble Verified on Full 5-Fold CV:", flush=True)
    for k, m in v5["individual_models"].items():
        print(
            f"  {k:13s} | Train={m['train_rmse_mean']:.4f} | Val={m['val_rmse_mean']:.4f} "
            f"+/- {m['val_rmse_std']:.4f} | Gap={m['gap_val_minus_train']:+.4f} "
            f"({m['rel_gap_pct']:+.1f}%) | MAE={m['val_mae_mean']:.4f} | R2={m['val_r2_mean']:.4f}",
            flush=True,
        )
    ens = v5["equal_ensemble"]
    if ens is not None:
        print(
            f"  ENSEMBLE (3m) | Train={ens['train_rmse_mean']:.4f} "
            f"| Val={ens['val_rmse_mean']:.4f} +/- {ens['val_rmse_std']:.4f} "
            f"| Gap={ens['gap_val_minus_train']:+.4f} ({ens['rel_gap_pct']:+.1f}%) "
            f"| MAE={ens['val_mae_mean']:.4f} | R2={ens['val_r2_mean']:.4f}",
            flush=True,
        )
    print(f"\nSaved report: {DEFAULT_OUTPUT_PATH} ({report['total_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
