
import pandas as pd
import numpy as np

train = pd.read_csv("data/train-test.csv")
validation = pd.read_csv("data/validation.csv")

# Convert date columns
train["date"] = pd.to_datetime(train["date"])
validation["date"] = pd.to_datetime(validation["date"])

print("\n" + "=" * 75)
print("1. NUMERICAL FEATURE SUMMARY")
print("=" * 75)

numeric_cols = [
    "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon",
    "distance", "weight",
    "market_index", "quote_signal"
]

print(train[numeric_cols].describe().round(2).to_string())

print("\n" + "=" * 75)
print("2. WEIGHT DATA QUALITY")
print("=" * 75)

print("Negative weights:", (train["weight"] < 0).sum())
print("Zero weights:", (train["weight"] == 0).sum())
print("Missing weights:", train["weight"].isna().sum())

print("\nNegative weight examples:")
print(
    train.loc[train["weight"] < 0,
              ["load_id", "weight", "distance", "equipment"]]
    .head(10).to_string(index=False)
)

print("\n" + "=" * 75)
print("3. CATEGORICAL FEATURE DISTRIBUTION")
print("=" * 75)

categorical_cols = ["pickup", "delivery", "equipment"]

for col in categorical_cols:
    print(f"\n{col}")
    print("Unique values:", train[col].nunique())
    print("Missing values:", train[col].isna().sum())
    print("Most frequent values:")
    print(train[col].value_counts().head(10).to_string())

print("\n" + "=" * 75)
print("4. UNSEEN CATEGORIES IN VALIDATION")
print("=" * 75)

for col in categorical_cols:
    train_categories = set(train[col].dropna().unique())
    validation_categories = set(validation[col].dropna().unique())

    unseen = validation_categories - train_categories

    print(f"\n{col}: {len(unseen)} unseen categories")
    print(sorted(unseen))

print("\n" + "=" * 75)
print("5. TARGET DISTRIBUTION")
print("=" * 75)

print(train["posted_rate"].describe(
    percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]
).round(2).to_string())

print("\nTarget values above selected thresholds:")

for threshold in [5000, 10000, 15000, 20000]:
    count = (train["posted_rate"] > threshold).sum()
    percentage = count / len(train) * 100

    print(
        f"Above ${threshold:,}: "
        f"{count:,} rows ({percentage:.3f}%)"
    )

print("\n" + "=" * 75)
print("6. MONTHLY TARGET DISTRIBUTION")
print("=" * 75)

monthly = (
    train.set_index("date")
    .resample("ME")["posted_rate"]
    .agg(["count", "mean", "median", "min", "max"])
)

print(monthly.round(2).to_string())

print("\n" + "=" * 75)
print("7. DISTANCE AND RATE PER MILE")
print("=" * 75)

print("Non-positive distances:", (train["distance"] <= 0).sum())

valid_distance = train["distance"] > 0

train["rate_per_mile"] = np.where(
    valid_distance,
    train["posted_rate"] / train["distance"],
    np.nan
)

print("\nRate per mile summary:")
print(train["rate_per_mile"].describe(
    percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]
).round(3).to_string())

print("\n" + "=" * 75)
print("EDA DATA QUALITY CHECK COMPLETE")
print("=" * 75)
