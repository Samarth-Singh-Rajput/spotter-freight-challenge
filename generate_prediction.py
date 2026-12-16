
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from prepare_data import prepare_features


# 1. Load final model
model = CatBoostRegressor()
model.load_model("final_catboost_model.cbm")


# 2. Load original datasets
validation = pd.read_csv("data/validation.csv")
december_original = pd.read_csv("data/december-chart-inputs.csv")

# Preserve the original seven-column structure
expected_columns = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate"
]

if list(december_original.columns) != expected_columns:
    raise ValueError(
        "December input must contain the original seven columns "
        "in the expected order."
    )

# Prepare copies for model inference
validation_features = prepare_features(validation)
december_features = prepare_features(december_original)


# 3. Prepare model features
FEATURES = model.feature_names_
CAT_FEATURES = ["pickup", "delivery", "equipment", "route"]


def prepare_input(df):
    df = df.copy()

    for col in FEATURES:
        if col not in df.columns:
            df[col] = np.nan

    X = df[FEATURES].copy()

    for col in CAT_FEATURES:
        X[col] = X[col].fillna("Unknown").astype(str)

    return X


X_validation = prepare_input(validation_features)
X_december = prepare_input(december_features)


# 4. Generate predictions
validation_predictions = np.expm1(
    model.predict(X_validation)
)

december_predictions = np.expm1(
    model.predict(X_december)
)


# 5. Save validation predictions
template = pd.read_csv(
    "data/validation-predictions-template.csv"
)

prediction_df = pd.DataFrame({
    "load_id": validation["load_id"],
    "predicted_rate": validation_predictions
})

output = template[["load_id"]].merge(
    prediction_df,
    on="load_id",
    how="left",
    validate="one_to_one"
)

output.to_csv("validation_predictions.csv", index=False)


# 6. Save December predictions in original format
december_output = december_original.copy()
december_output["predicted_rate"] = december_predictions

december_output = december_output[expected_columns]

december_output.to_csv(
    "data/december-chart-inputs.csv",
    index=False
)


# 7. Verify outputs
print("\nPREDICTION GENERATION COMPLETE")
print("-" * 40)

print("Validation rows:", len(output))
print("Missing validation predictions:",
      output["predicted_rate"].isna().sum())

print("\nDecember rows:", len(december_output))
print("Missing December predictions:",
      december_output["predicted_rate"].isna().sum())

print("December columns:", list(december_output.columns))

print("\nDecember prediction summary:")
print(december_output["predicted_rate"].describe())

print("\nFiles saved:")
print("1. validation_predictions.csv")
print("2. data/december-chart-inputs.csv")
