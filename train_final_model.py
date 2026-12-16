
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from prepare_data import prepare_features


# Load all labeled data
df = pd.read_csv("data/train-test.csv")
df = prepare_features(df)

target = "posted_rate"

features = [
    col for col in df.columns
    if col not in ["load_id", target, "date"]
]

X = df[features].copy()
y = np.log1p(df[target])

cat_features = ["pickup", "delivery", "equipment", "route"]

for col in cat_features:
    X[col] = X[col].fillna("Unknown").astype(str)


# Train final model
model = CatBoostRegressor(
    iterations=409,
    learning_rate=0.03,
    depth=8,
    loss_function="RMSE",
    l2_leaf_reg=5,
    random_seed=42,
    verbose=100,
    thread_count=-1
)

print("Training final model on all labeled data...")
print("Training rows:", len(X))
print("Features:", len(features))

model.fit(
    X,
    y,
    cat_features=cat_features
)

model.save_model("final_catboost_model.cbm")

print("\nFinal model trained successfully.")
print("Saved as: final_catboost_model.cbm")
