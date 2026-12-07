
# ==================================================
# USED CAR PRICE PREDICTION
# PHASE 3: MACHINE LEARNING MODEL TRAINING
# ==================================================

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_PATH = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    PROJECT_PATH, "Dataset", "cleaned_car_data.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_PATH, "Web_PyCharm", "model.pkl"
)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# --------------------------------------------------
# 3. FEATURES AND TARGET
# --------------------------------------------------

features = [
    "Present_Price",
    "Kms_Driven",
    "Car_Age",
    "Fuel_Type",
    "Seller_Type",
    "Transmission",
    "Owner"
]

X = df[features]
y = df["Selling_Price"]

# Categorical and numerical columns
numeric_features = [
    "Present_Price",
    "Kms_Driven",
    "Car_Age",
    "Owner"
]

categorical_features = [
    "Fuel_Type",
    "Seller_Type",
    "Transmission"
]

# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# --------------------------------------------------
# 5. TRAIN TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# --------------------------------------------------
# 6. MACHINE LEARNING ALGORITHMS
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
}

results = []
trained_models = {}

# --------------------------------------------------
# 7. TRAIN AND EVALUATE
# --------------------------------------------------

for name, algorithm in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", algorithm)
        ]
    )

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    predictions = pipeline.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test, predictions
    )

    results.append({
        "Algorithm": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2 Score": round(r2, 3)
    })

    trained_models[name] = pipeline

    print("\nAlgorithm:", name)
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))

# --------------------------------------------------
# 8. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# --------------------------------------------------
# 9. SELECT BEST MODEL
# --------------------------------------------------

best_model_name = results_df.sort_values(
    by="MAE"
).iloc[0]["Algorithm"]

best_model = trained_models[best_model_name]

print("\nBest Algorithm:", best_model_name)

# --------------------------------------------------
# 10. SAVE BEST MODEL
# --------------------------------------------------

os.makedirs(
    os.path.dirname(MODEL_PATH),
    exist_ok=True
)

joblib.dump(best_model, MODEL_PATH)

print("\nBest Model Saved Successfully!")
print("Model Location:", MODEL_PATH)

# Save comparison report
REPORT_PATH = os.path.join(
    PROJECT_PATH,
    "Dataset",
    "model_comparison.csv"
)

results_df.to_csv(
    REPORT_PATH,
    index=False
)

print("\nModel Comparison Report Saved!")
print("\nPHASE 3 COMPLETED SUCCESSFULLY!")

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

joblib.dump(best_model, MODEL_PATH)

print("Best Model Saved Successfully!")
print("Model Location:", MODEL_PATH)