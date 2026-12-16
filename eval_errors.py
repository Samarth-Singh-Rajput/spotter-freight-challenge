
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from prepare_data import prepare_features

df = pd.read_csv("data/train-test.csv")
df = prepare_features(df)

train_df = df[df["date"] < "2025-09-01"].copy()
valid_df = df[
    (df["date"] >= "2025-09-01") &
    (df["date"] < "2025-11-01")
].copy()

target = "posted_rate"

features = [
    col for col in df.columns
    if col not in ["load_id", target, "date"]
]

X_train = train_df[features].copy()
X_valid = valid_df[features].copy()

cat_features = ["pickup", "delivery", "equipment", "route"]

for col in cat_features:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)
    X_valid[col] = X_valid[col].fillna("Unknown").astype(str)

model = CatBoostRegressor()
model.load_model("catboost_log_model.cbm")

predictions = np.expm1(model.predict(X_valid))

results = valid_df[[target]].copy()
results["predicted_rate"] = predictions
results["absolute_error"] = (
    results[target] - results["predicted_rate"]
).abs()

results["rate_group"] = pd.cut(
    results[target],
    bins=[0, 2000, 4000, 6000, 10000, float("inf")],
    labels=["0-2k", "2k-4k", "4k-6k", "6k-10k", "10k+"]
)

print("\nLOG-TARGET MODEL: ERROR BY RATE GROUP")

print(
    results.groupby("rate_group", observed=False)
    .agg(
        count=(target, "count"),
        MAE=("absolute_error", "mean")
    )
)

print("\nTOP 10 LARGEST ERRORS")

print(
    results.nlargest(10, "absolute_error")[
        [target, "predicted_rate", "absolute_error"]
    ].to_string(index=False)
)
