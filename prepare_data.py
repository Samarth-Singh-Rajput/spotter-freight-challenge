import pandas as pd
import numpy as np

TRAIN_PATH = "data/train-test.csv"
VALIDATION_PATH = "data/validation.csv"
DECEMBER_PATH = "data/december-chart-inputs.csv"


def prepare_features(df):
    df = df.copy()

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Handle invalid and missing weights
    df["weight_missing_or_invalid"] = (
        df["weight"].isna() | (df["weight"] < 0)
    ).astype(int)

    df.loc[df["weight"] < 0, "weight"] = np.nan

    # Missing market index indicator
    if "market_index" in df.columns:
        df["market_index_missing"] = (
            df["market_index"].isna()
        ).astype(int)
    else:
        df["market_index_missing"] = 1
        df["market_index"] = np.nan

    # Route feature
    df["route"] = (
        df["pickup"].astype(str)
        + " -> "
        + df["delivery"].astype(str)
    )

    # Date features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    df["weekofyear"] = (
        df["date"].dt.isocalendar().week.astype(float)
    )

    return df


def main():
    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)
    december = pd.read_csv(DECEMBER_PATH)

    train = prepare_features(train)
    validation = prepare_features(validation)
    december = prepare_features(december)

    print("Feature preparation completed.\n")

    for name, df in [
        ("Training", train),
        ("Validation", validation),
        ("December", december),
    ]:
        print(f"{name}: {df.shape}")
        print("Missing values in weight:",
              df["weight"].isna().sum())
        print("Missing values in market_index:",
              df["market_index"].isna().sum())
        print()

    print("New features:")
    print([
        "route",
        "weight_missing_or_invalid",
        "market_index_missing",
        "year",
        "month",
        "day",
        "dayofweek",
        "dayofyear",
        "weekofyear",
    ])


if __name__ == "__main__":
    main()