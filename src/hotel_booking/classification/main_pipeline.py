from .preprocessing import MakeClassificationCSV
from .data_split import split_data


def main():

    print("=" * 50)
    print("HOTEL CANCELLATION CLASSIFICATION")
    print("=" * 50)

    df = MakeClassificationCSV()

    (
        X_train, X_test,
        y_train, y_test,
        groups_train, groups_test
    ) = split_data(df)


if __name__ == "__main__":
    main()