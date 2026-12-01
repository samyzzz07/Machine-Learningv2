from .preprocessing import MakeClassificationCSV
from .data_split import split_data
from .feature_transformer import build_preprocessor


def main():

    print("=" * 50)
    print("HOTEL CANCELLATION CLASSIFICATION")
    print("=" * 50)

    # Step 1: Dataset preparation
    df = MakeClassificationCSV()

    # Step 2: Data splitting
    (
        X_train, X_test,
        y_train, y_test,
        groups_train, groups_test
    ) = split_data(df)

    # Step 3: Feature transformation
    preprocessor = build_preprocessor()

    X_train_transformed = preprocessor.fit_transform(X_train)

    X_test_transformed = preprocessor.transform(X_test)

    print("\nBefore transformation:")
    print("Training:", X_train.shape)
    print("Testing:", X_test.shape)

    print("\nAfter transformation:")
    print("Training:", X_train_transformed.shape)
    print("Testing:", X_test_transformed.shape)


if __name__ == "__main__":
    main()