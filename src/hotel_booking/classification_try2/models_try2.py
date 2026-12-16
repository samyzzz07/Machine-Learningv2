from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

try:
    from .feature_transformer_try2 import build_preprocessor_try2
except ImportError:
    from feature_transformer_try2 import build_preprocessor_try2


# ==================== HGB TUNED PARAMS (SAME AS YOUR hgb_tuned.py) ====================

HGB_TUNED_PARAMS = {
    "learning_rate": 0.03293254149385389,
    "max_iter": 400,
    "max_leaf_nodes": 111,
    "max_depth": 12,
    "min_samples_leaf": 10,
    "l2_regularization": 1.0,
    "max_bins": 255,
}


# ==================== TRY 2 MODELS ====================


def build_lr_try2(include_additional=True, class_weight=None):
    preprocessor = build_preprocessor_try2(
        include_additional=include_additional,
        scale_numeric=True,
    )
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        class_weight=class_weight,
        random_state=42,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


def build_rf_try2(include_additional=True, class_weight=None):
    preprocessor = build_preprocessor_try2(
        include_additional=include_additional,
        scale_numeric=False,
    )
    model = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


def build_hgb_try2(include_additional=True, class_weight=None, tuned=True):
    preprocessor = build_preprocessor_try2(
        include_additional=include_additional,
        scale_numeric=False,
    )
    if tuned:
        model = HistGradientBoostingClassifier(
            **HGB_TUNED_PARAMS,
            class_weight=class_weight,
            early_stopping=False,
            random_state=42,
        )
    else:
        model = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=100,
            max_leaf_nodes=31,
            class_weight=class_weight,
            early_stopping=False,
            random_state=42,
        )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


def build_lgbm_try2(include_additional=True, class_weight=None):
    preprocessor = build_preprocessor_try2(
        include_additional=include_additional,
        scale_numeric=False,
    )
    model = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )
