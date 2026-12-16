"""PCA fitting and transformation."""

import numpy as np
from sklearn.decomposition import PCA

from hotel_booking.clustering.config import PCA_VARIANCES, SEED


def fit_pca_spaces(X_train, variance_targets=PCA_VARIANCES):
    X_train = np.asarray(X_train, dtype=float)
    full = PCA(random_state=SEED).fit(X_train)
    cumulative = np.cumsum(full.explained_variance_ratio_)
    spaces, models = {"raw": X_train}, {}
    for target in variance_targets:
        n = int(np.searchsorted(cumulative, target) + 1)
        name = f"pca{int(target * 100)}"
        model = PCA(n_components=n, random_state=SEED)
        spaces[name] = model.fit_transform(X_train)
        models[name] = model
    return spaces, models, cumulative


def transform_future(X, models):
    result = {"raw": np.asarray(X, dtype=float)}
    for name, model in models.items():
        result[name] = model.transform(X)
    return result
