
# =====================================================
# USED CAR PRICE PREDICTION
# FLASK WEB APPLICATION
# =====================================================

from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

# -----------------------------------------------------
# 1. INITIALIZE FLASK
# -----------------------------------------------------

app = Flask(__name__)

# -----------------------------------------------------
# 2. LOAD MACHINE LEARNING MODEL
# -----------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "model.pkl not found! Train the ML model in Spyder first."
    )

model = joblib.load(MODEL_PATH)

print("Machine Learning Model Loaded Successfully!")

# -----------------------------------------------------
# 3. HOME PAGE
# -----------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------------------------------
# 4. PRICE PREDICTION
# -----------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get input from HTML form

        car_name = request.form.get("car_name", "").strip()

        year = int(request.form["year"])

        present_price = float(
            request.form["present_price"]
        )

        kms_driven = float(
            request.form["kms_driven"]
        )

        fuel_type = request.form["fuel_type"]

        seller_type = request.form["seller_type"]

        transmission = request.form["transmission"]

        owner = int(request.form["owner"])

        # ---------------------------------------------
        # VALIDATE USER INPUT
        # ---------------------------------------------

        if not car_name:
            raise ValueError("Please enter car name.")

        if year < 1980 or year > 2026:
            raise ValueError("Enter a valid manufacturing year.")

        if present_price <= 0:
            raise ValueError("Present price must be greater than zero.")

        if kms_driven < 0:
            raise ValueError("Kilometres cannot be negative.")

        if owner not in [0, 1, 2, 3, 4]:
            raise ValueError("Invalid owner selection.")

        if fuel_type not in ["Petrol", "Diesel", "CNG"]:
            raise ValueError("Invalid fuel type.")

        if seller_type not in ["Dealer", "Individual"]:
            raise ValueError("Invalid seller type.")

        if transmission not in ["Manual", "Automatic"]:
            raise ValueError("Invalid transmission.")

        # ---------------------------------------------
        # FEATURE ENGINEERING
        # ---------------------------------------------

        car_age = 2026 - year

        # ---------------------------------------------
        # CREATE INPUT DATAFRAME
        # ---------------------------------------------

        input_data = pd.DataFrame([{

            "Present_Price": present_price,

            "Kms_Driven": kms_driven,

            "Car_Age": car_age,

            "Fuel_Type": fuel_type,

            "Seller_Type": seller_type,

            "Transmission": transmission,

            "Owner": owner

        }])

        # ---------------------------------------------
        # PREDICT CAR PRICE
        # ---------------------------------------------

        prediction = model.predict(input_data)[0]

        prediction = max(0, float(prediction))

        # ---------------------------------------------
        # DISPLAY RESULT
        # ---------------------------------------------

        return render_template(
            "result.html",

            car_name=car_name,

            predicted_price=round(prediction, 2),

            year=year,

            kms_driven=kms_driven,

            fuel_type=fuel_type,

            transmission=transmission
        )

    except (ValueError, TypeError):
        return render_template(
            "index.html",
            error="Invalid input. Please check all car details."
        )

    except Exception as e:
        app.logger.exception("Prediction failed")
        return render_template(
            "index.html",
            error="Prediction failed. Please check the model and input data."
        )


# -----------------------------------------------------
# 5. RUN FLASK APPLICATION
# -----------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5001
    )
