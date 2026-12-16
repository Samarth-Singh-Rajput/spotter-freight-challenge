
import pandas as pd
import numpy as np

df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])

# Calculate rate per mile
df["rate_per_mile"] = df["posted_rate"] / df["distance"]

# Select unusually high target values
high = df[df["posted_rate"] > 10000].copy()

print("=" * 80)
print("HIGH-RATE RECORDS")
print("=" * 80)

print("Number of records:", len(high))

print("\nTarget summary:")
print(high["posted_rate"].describe().round(2))

print("\n" + "=" * 80)
print("HIGH-RATE RECORDS BY EQUIPMENT")
print("=" * 80)

print(
    high.groupby("equipment")["posted_rate"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
    .to_string()
)

print("\n" + "=" * 80)
print("HIGH-RATE RECORDS BY MONTH")
print("=" * 80)

print(
    high.groupby(high["date"].dt.month)["posted_rate"]
    .agg(["count", "mean", "median", "max"])
    .round(2)
    .to_string()
)

print("\n" + "=" * 80)
print("HIGH-RATE ROUTES")
print("=" * 80)

print(
    high.groupby(["pickup", "delivery"])
    .agg(
        records=("posted_rate", "count"),
        average_rate=("posted_rate", "mean"),
        max_rate=("posted_rate", "max")
    )
    .sort_values("records", ascending=False)
    .head(15)
    .round(2)
    .to_string()
)

print("\n" + "=" * 80)
print("TOP 15 HIGHEST-RATE LOADS")
print("=" * 80)

columns = [
    "load_id", "pickup", "delivery", "distance",
    "equipment", "weight", "date",
    "market_index", "quote_signal",
    "posted_rate", "rate_per_mile"
]

print(
    high.sort_values("posted_rate", ascending=False)[columns]
    .head(15)
    .round(2)
    .to_string(index=False)
)

print("\n" + "=" * 80)
print("HIGH-RATE RECORD INVESTIGATION COMPLETE")
print("=" * 80)
