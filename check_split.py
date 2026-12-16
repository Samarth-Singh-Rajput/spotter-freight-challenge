import pandas as pd

df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])

train = df[df["date"] < "2025-09-01"].copy()

validation = df[
    (df["date"] >= "2025-09-01") &
    (df["date"] < "2025-11-01")
].copy()

print("CHRONOLOGICAL SPLIT")
print("-" * 40)

print("\nTraining set:")
print("Rows:", len(train))
print("Start:", train["date"].min())
print("End:", train["date"].max())

print("\nInternal validation set:")
print("Rows:", len(validation))
print("Start:", validation["date"].min())
print("End:", validation["date"].max())

print("\nTotal rows:", len(train) + len(validation))
print("Original rows:", len(df))