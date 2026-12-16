"""Leak-free scikit-learn preprocessing pipelines (encoders, scalers, imputers)."""

import numpy as np
import pandas as pd
from config import RANDOM_SEED
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Leak-free frequency encoder fitted strictly on training folds."""

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.maps_ = {}
        n = len(X_df)
        for col in X_df.columns:
            vc = X_df[col].value_counts(dropna=False) / max(n, 1)
            self.maps_[col] = vc.to_dict()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X)
        cols = []
        for col in X_df.columns:
            mp = self.maps_[col]
            cols.append(X_df[col].map(mp).fillna(0.0).to_numpy(dtype=float))
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"freq_{i}" for i in range(len(self.maps_))])
        return np.array([f"{f}_freq" for f in input_features])


def build_preprocessor(
    num_cols: list[str],
    high_card_cols: list[str],
    low_card_cols: list[str],
    encoding: str = "target_ohe",
    scaling: str = "none",
    min_frequency: int = 10,
) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer for experiments.

    encoding options:
      - 'ohe': OneHotEncoder(min_frequency) for all categoricals
      - 'target_ohe': TargetEncoder for high-card + OneHotEncoder for low-card
      - 'freq_ohe': FrequencyEncoder for high-card + OneHotEncoder for low-card
      - 'target_freq_ohe': Both TargetEncoder AND FrequencyEncoder for high-card + OHE for low-card
      - 'ordinal': OrdinalEncoder for all categoricals (tree-friendly)

    scaling options:
      - 'none', 'robust', 'standard', 'quantile'
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scaling == "robust":
        num_steps.append(("scaler", RobustScaler()))
    elif scaling == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaling == "quantile":
        num_steps.append(
            ("scaler", QuantileTransformer(output_distribution="normal", random_state=RANDOM_SEED))
        )
    num_pipe = Pipeline(num_steps)

    ohe_low = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = [("num", num_pipe, num_cols)]

    if encoding == "ohe":
        ohe_all = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=min_frequency,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("cat_ohe", ohe_all, high_card_cols + low_card_cols))

    elif encoding == "target_ohe":
        te_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("te", TargetEncoder(smooth="auto", cv=5, random_state=RANDOM_SEED)),
            ]
        )
        transformers.append(("cat_te", te_pipe, high_card_cols))
        transformers.append(("cat_ohe", ohe_low, low_card_cols))

    elif encoding == "freq_ohe":
        fe_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("fe", FrequencyEncoder()),
            ]
        )
        transformers.append(("cat_fe", fe_pipe, high_card_cols))
        transformers.append(("cat_ohe", ohe_low, low_card_cols))

    elif encoding == "target_freq_ohe":
        te_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("te", TargetEncoder(smooth="auto", cv=5, random_state=RANDOM_SEED)),
            ]
        )
        fe_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("fe", FrequencyEncoder()),
            ]
        )
        transformers.append(("cat_te", te_pipe, high_card_cols))
        transformers.append(("cat_fe", fe_pipe, high_card_cols))
        transformers.append(("cat_ohe", ohe_low, low_card_cols))

    elif encoding == "ordinal":
        ord_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ord",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        transformers.append(("cat_ord", ord_pipe, high_card_cols + low_card_cols))
    else:
        raise ValueError(f"Unknown encoding: {encoding}")

    return ColumnTransformer(transformers=transformers, remainder="drop")
