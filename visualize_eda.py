
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])

output_dir = Path("eda_plots")
output_dir.mkdir(exist_ok=True)

# 1. Target distribution
plt.figure(figsize=(10, 5))
plt.hist(df["posted_rate"], bins=100)
plt.title("Distribution of Freight Rates")
plt.xlabel("Posted Rate ($)")
plt.ylabel("Number of Loads")
plt.tight_layout()
plt.savefig(output_dir / "target_distribution.png", dpi=150)
plt.close()

# 2. Target distribution excluding extreme tail
plt.figure(figsize=(10, 5))
plt.hist(df.loc[df["posted_rate"] <= 10000, "posted_rate"], bins=80)
plt.title("Freight Rate Distribution (Rates <= $10,000)")
plt.xlabel("Posted Rate ($)")
plt.ylabel("Number of Loads")
plt.tight_layout()
plt.savefig(output_dir / "target_distribution_normal.png", dpi=150)
plt.close()

# 3. Monthly median freight rate
monthly = df.set_index("date").resample("ME")["posted_rate"].median()

plt.figure(figsize=(10, 5))
plt.plot(monthly.index, monthly.values, marker="o")
plt.title("Monthly Median Freight Rate")
plt.xlabel("Month")
plt.ylabel("Median Posted Rate ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_dir / "monthly_median_rate.png", dpi=150)
plt.close()

# 4. Freight rate by equipment
plt.figure(figsize=(9, 5))
df.boxplot(column="posted_rate", by="equipment")
plt.title("Freight Rate by Equipment Type")
plt.suptitle("")
plt.xlabel("Equipment")
plt.ylabel("Posted Rate ($)")
plt.tight_layout()
plt.savefig(output_dir / "rate_by_equipment.png", dpi=150)
plt.close()

# 5. Rate per mile
df["rate_per_mile"] = df["posted_rate"] / df["distance"]

plt.figure(figsize=(10, 5))
plt.hist(df["rate_per_mile"], bins=100)
plt.title("Distribution of Freight Rate per Mile")
plt.xlabel("Rate per Mile ($)")
plt.ylabel("Number of Loads")
plt.tight_layout()
plt.savefig(output_dir / "rate_per_mile.png", dpi=150)
plt.close()

print("EDA visualizations generated successfully.")
print(f"Saved in: {output_dir.resolve()}")
print("\nGenerated files:")
for path in sorted(output_dir.glob("*.png")):
    print(path.name)
