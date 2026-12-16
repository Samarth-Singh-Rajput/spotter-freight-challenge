
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")

files = {
    "Training data": "train-test.csv",
    "Validation data": "validation.csv",
    "Prediction template": "validation-predictions-template.csv",
    "December chart inputs": "december-chart-inputs.csv",
}

for name, filename in files.items():
    path = DATA_DIR / filename

    print("\n" + "=" * 80)
    print(f"{name}: {filename}")
    print("=" * 80)

    df = pd.read_csv(path)

    print(f"\nShape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if missing.any() else "No missing values")

    print(f"\nDuplicate rows: {df.duplicated().sum():,}")

    if "load_id" in df.columns:
        print(f"Duplicate load IDs: {df['load_id'].duplicated().sum():,}")

    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce")
        print(f"\nDate range: {dates.min()} to {dates.max()}")
        print(f"Invalid dates: {dates.isna().sum()}")

    if "posted_rate" in df.columns:
        print("\nTarget variable: posted_rate")
        print(df["posted_rate"].describe().to_string())

        print("\nNon-positive target values:")
        print((df["posted_rate"] <= 0).sum())

print("\n" + "=" * 80)
print("DATASET INSPECTION COMPLETE")
print("=" * 80)
