
# ==================================================
# USED CAR PRICE PREDICTION
# PHASE 2: DATA CLEANING AND EDA
# ==================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Project paths
PROJECT_PATH = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_PATH = os.path.join(
    PROJECT_PATH, "Dataset", "car_data.csv"
)

OUTPUT_PATH = os.path.join(
    PROJECT_PATH, "Dataset", "cleaned_car_data.csv"
)

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("Original Dataset Shape:", df.shape)

# --------------------------------------------------
# 1. DATASET INFORMATION
# --------------------------------------------------

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# --------------------------------------------------
# 2. MISSING VALUES
# --------------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Handle missing values
df.dropna(inplace=True)

print("\nAfter Removing Duplicates and Missing Values:")
print(df.shape)

# --------------------------------------------------
# 3. DATA CLEANING
# --------------------------------------------------

# Remove invalid prices and kilometres
df = df[
    (df["Selling_Price"] > 0) &
    (df["Present_Price"] > 0) &
    (df["Kms_Driven"] >= 0)
].copy()

# Keep cars only, remove bikes
df = df[
    ~df["Car_Name"].str.lower().str.contains(
        "bike|bullet|scooty|scooter|activa|pulsar",
        na=False
    )
].copy()

print("\nAfter Filtering Invalid Records:")
print(df.shape)

# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

CURRENT_YEAR = 2026

df["Car_Age"] = CURRENT_YEAR - df["Year"]

# Remove unrealistic car ages
df = df[
    (df["Car_Age"] >= 0) &
    (df["Car_Age"] <= 40)
].copy()

# --------------------------------------------------
# 5. SAVE CLEANED DATASET
# --------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned Dataset Saved Successfully!")
print("Final Shape:", df.shape)

# --------------------------------------------------
# 6. SELLING PRICE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    df["Selling_Price"],
    kde=True
)

plt.title("Selling Price Distribution")
plt.xlabel("Selling Price (Lakhs)")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 7. CAR AGE VS SELLING PRICE
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="Car_Age",
    y="Selling_Price"
)

plt.title("Car Age vs Selling Price")
plt.xlabel("Car Age")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 8. FUEL TYPE ANALYSIS
# --------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Fuel_Type",
    y="Selling_Price"
)

plt.title("Fuel Type vs Selling Price")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 9. TRANSMISSION ANALYSIS
# --------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Transmission",
    y="Selling_Price"
)

plt.title("Transmission vs Selling Price")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 10. CORRELATION HEATMAP
# --------------------------------------------------

numeric_df = df.select_dtypes(
    include=np.number
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nPHASE 2 COMPLETED SUCCESSFULLY!")
