from sklearn.model_selection import StratifiedGroupKFold


def split_data(df):

    # Separate features and target
    X = df.drop(columns=["IsCanceled"])
    y = df["IsCanceled"]

    # Group identical feature records
    groups = X.groupby(
        list(X.columns),
        sort=False,
        dropna=False
    ).ngroup()

    # Split dataset into approximately 80% and 20%
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    groups_train = groups.iloc[train_idx]
    groups_test = groups.iloc[test_idx]

    # Verify that no group appears in both sets
    overlap = set(groups_train) & set(groups_test)

    assert len(overlap) == 0

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True))

    print("\nOverlapping groups:", len(overlap))

    return (
        X_train, X_test,
        y_train, y_test,
        groups_train, groups_test
    )