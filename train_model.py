
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from prepare_data import prepare_features



# 1. Load and prepare data


df = pd.read_csv("data/train-test.csv")
df = prepare_features(df)

# Chronological split: Jan-Aug for training, Sep-Oct for validation
train_df = df[df["date"] < "2025-09-01"].copy()

valid_df = df[
    (df["date"] >= "2025-09-01") &
    (df["date"] < "2025-11-01")
].copy()

TARGET = "posted_rate"

# Exclude ID, target and raw date
FEATURES = [
    col for col in df.columns
    if col not in ["load_id", TARGET, "date"]
]

X_train = train_df[FEATURES].copy()
X_valid = valid_df[FEATURES].copy()

y_train = train_df[TARGET]
y_valid = valid_df[TARGET]



# 2. Handle categorical features


CAT_FEATURES = ["pickup", "delivery", "equipment", "route"]

for col in CAT_FEATURES:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)
    X_valid[col] = X_valid[col].fillna("Unknown").astype(str)



# 3. Train CatBoost


model = CatBoostRegressor(
    iterations=3000,
    learning_rate=0.03,
    depth=8,
    loss_function="MAE",
    eval_metric="MAE",
    l2_leaf_reg=5,
    random_seed=42,
    od_type="Iter",
    od_wait=150,
    verbose=200,
    thread_count=-1
)

print("\nStarting CatBoost training...")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_valid))
print("Features:", len(FEATURES))

model.fit(
    X_train,
    y_train,
    cat_features=CAT_FEATURES,
    eval_set=(X_valid, y_valid),
    early_stopping_rounds=150,
    use_best_model=True
)



# 4. Evaluate model


predictions = model.predict(X_valid)

mae = mean_absolute_error(y_valid, predictions)
rmse = np.sqrt(mean_squared_error(y_valid, predictions))
r2 = r2_score(y_valid, predictions)

print("\n" + "=" * 45)
print("CHRONOLOGICAL VALIDATION RESULTS")
print("=" * 45)

print(f"MAE:  ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R²:   {r2:.4f}")

print("\nBest iteration:", model.get_best_iteration())


model.save_model("catboost_model.cbm")

print("\nModel saved as catboost_model.cbm")
