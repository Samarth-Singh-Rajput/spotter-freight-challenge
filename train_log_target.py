
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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

# Transform target using natural logarithm
y_train = np.log1p(train_df[target])
y_valid = valid_df[target]

model = CatBoostRegressor(
    iterations=3000,
    learning_rate=0.03,
    depth=8,
    loss_function="RMSE",
    eval_metric="RMSE",
    l2_leaf_reg=5,
    random_seed=42,
    od_type="Iter",
    od_wait=150,
    verbose=200,
    thread_count=-1
)

print("Training log-target CatBoost model...")

model.fit(
    X_train,
    y_train,
    cat_features=cat_features,
    eval_set=(X_valid, np.log1p(y_valid)),
    early_stopping_rounds=150,
    use_best_model=True
)

# Convert predictions back to dollar values
log_predictions = model.predict(X_valid)
predictions = np.expm1(log_predictions)

mae = mean_absolute_error(y_valid, predictions)
rmse = np.sqrt(mean_squared_error(y_valid, predictions))
r2 = r2_score(y_valid, predictions)

print("\nLOG-TARGET VALIDATION RESULTS")
print(f"MAE:  ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R²:   {r2:.4f}")
print("Best iteration:", model.get_best_iteration())

model.save_model("catboost_log_model.cbm")
print("Model saved.")
