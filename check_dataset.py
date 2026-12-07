
# ==========================================
# USED CAR PRICE PREDICTION
# PHASE 1: DATASET VERIFICATION
# ==========================================

import pandas as pd
import os

# Project main folder
PROJECT_PATH = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Dataset path
DATASET_PATH = os.path.join(
    PROJECT_PATH,
    "Dataset",
    "car_data.csv"
)

# Check dataset exists
if not os.path.exists(DATASET_PATH):
    print("ERROR: Dataset file not found!")
    
else:
    print("Dataset found successfully!")

    # Load dataset
    df = pd.read_csv(DATASET_PATH)

    print("\n========== DATASET INFORMATION ==========")

    # Display first 5 records
    print("\nFirst 5 Records:")
    print(df.head())

    # Total rows and columns
    print("\nDataset Shape:")
    print(df.shape)

    # Column names
    print("\nColumn Names:")
    print(df.columns.tolist())

    # Data types
    print("\nData Types:")
    print(df.dtypes)

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nPHASE 1 DATASET CHECK COMPLETED!")
