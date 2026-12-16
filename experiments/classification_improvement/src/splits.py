"""Train/test and cross-validation splitting utilities."""

import numpy as np
import pandas as pd
from config import RANDOM_SEED
from sklearn.model_selection import StratifiedGroupKFold


def get_baseline_group_split(clf_df: pd.DataFrame):
    """
    Reproduce the EXACT train/test split from src/hotel_booking/classification/data_split.py:
    - Group identical feature vectors in H2_classification.csv
    - StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), Fold 0
    Returns (train_idx, test_idx, groups).
    """
    X = clf_df.drop(columns=["IsCanceled"])
    y = clf_df["IsCanceled"]

    groups = X.groupby(list(X.columns), sort=False, dropna=False).ngroup()

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping groups!"

    return train_idx, test_idx, groups


def get_cv_splits(
    X_train: pd.DataFrame, y_train: pd.Series, groups_train: pd.Series, n_splits: int = 5
):
    """Return deterministic StratifiedGroupKFold CV splits on training data only."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    return list(cv.split(X_train, y_train, groups_train))


def get_chronological_split(dates: pd.Series, cutoff_date: str = "2017-04-01"):
    """
    Chronological holdout split: train on arrival dates < cutoff_date, test on >= cutoff_date.
    Tests real-world future generalization across unseen months/seasons.
    """
    dt = pd.to_datetime(dates)
    cutoff = pd.Timestamp(cutoff_date)
    train_idx = np.where(dt < cutoff)[0]
    test_idx = np.where(dt >= cutoff)[0]
    return train_idx, test_idx
