
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------
# 1. Load the dataset
# --------------------------------

df = pd.read_csv("Unemployment in India.csv")

print("\nUNEMPLOYMENT DATASET")
print(df.head())

# --------------------------------
# 2. Clean column names
# --------------------------------

df.columns = df.columns.str.strip()

# Remove unnecessary spaces from text columns
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# Convert date column
df["Date"] = pd.to_datetime(
    df["Date"], dayfirst=True, errors="coerce"
)

# --------------------------------
# 3. Check dataset information
# --------------------------------

print("\nDATASET INFORMATION")
print(df.info())

print("\nMISSING VALUES")
print(df.isnull().sum())

# --------------------------------
# 4. Handle missing values
# --------------------------------

numeric_columns = df.select_dtypes(include=np.number).columns

df[numeric_columns] = df[numeric_columns].fillna(
    df[numeric_columns].median()
)

df = df.dropna(subset=["Region", "Date"])

# --------------------------------
# 5. Basic unemployment analysis
# --------------------------------

print("\nSTATISTICAL SUMMARY")
print(df.describe())

average_unemployment = df[
    "Estimated Unemployment Rate (%)"
].mean()

print("\nAverage Unemployment Rate:",
      round(average_unemployment, 2), "%")

# --------------------------------
# 6. Region-wise unemployment
# --------------------------------

region_data = df.groupby("Region")[
    "Estimated Unemployment Rate (%)"
].mean().sort_values(ascending=False)

print("\nREGION-WISE UNEMPLOYMENT RATE")
print(region_data)

print("\nHighest Unemployment Region:",
      region_data.idxmax())

print("Lowest Unemployment Region:",
      region_data.idxmin())

# --------------------------------
# 7. Create output folder
# --------------------------------

os.makedirs("graphs", exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------
# 8. Graph 1: Unemployment trend
# --------------------------------

monthly_data = df.groupby("Date")[
    "Estimated Unemployment Rate (%)"
].mean().sort_index()

plt.figure(figsize=(12, 5))
plt.plot(monthly_data.index, monthly_data.values,
         marker="o")

plt.title("Unemployment Rate Trend in India")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/unemployment_trend.png")
plt.show()

# --------------------------------
# 9. Graph 2: Region comparison
# --------------------------------

plt.figure(figsize=(12, 6))
region_data.plot(kind="bar")

plt.title("Average Unemployment Rate by Region")
plt.xlabel("Region")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=75)
plt.tight_layout()
plt.savefig("graphs/region_comparison.png")
plt.show()

# --------------------------------
# 10. Graph 3: Distribution
# --------------------------------

plt.figure(figsize=(9, 5))
sns.histplot(
    df["Estimated Unemployment Rate (%)"],
    bins=20,
    kde=True
)

plt.title("Distribution of Unemployment Rate")
plt.xlabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig("graphs/unemployment_distribution.png")
plt.show()

# --------------------------------
# 11. Graph 4: Area comparison
# --------------------------------

if "Area" in df.columns:
    area_data = df.groupby("Area")[
        "Estimated Unemployment Rate (%)"
    ].mean()

    plt.figure(figsize=(8, 5))
    area_data.plot(kind="bar")

    plt.title("Unemployment Rate by Area")
    plt.xlabel("Area")
    plt.ylabel("Unemployment Rate (%)")
    plt.tight_layout()
    plt.savefig("graphs/area_comparison.png")
    plt.show()

# --------------------------------
# 12. Save cleaned dataset
# --------------------------------

df.to_csv("cleaned_unemployment_data.csv", index=False)

print("\nPROJECT COMPLETED SUCCESSFULLY!")
print("All graphs saved in the graphs folder.")
print("Cleaned dataset saved successfully.")
