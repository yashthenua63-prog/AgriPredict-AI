import pandas as pd
import joblib


# ==============================
# Load Trained Model
# ==============================

model_path = "models/versions/agri_price_model.pkl"

model = joblib.load(model_path)

print("✅ Model Loaded Successfully")


# ==============================
# Input Data
# Same features used during training
# ==============================

input_data = {

    "crop": 2,
    "mandi": 0,
    "state": 0,

    "arrival_qty": 1500,

    "min_temp": 10,
    "max_temp": 25,
    "rainfall": 5,
    "humidity": 60,

    "month": 1,
    "season": 1,

    "previous_price": 2200,

    "price_7_days_avg": 2250,
    "price_30_days_avg": 2300,

    "festival": 0,

    "market_demand": 75,

    "day": 10,
    "year": 2025,

    "price_change": 50,

    "7_day_price_avg": 2250,
    "30_day_price_avg": 2300,

    "price_trend": 1,

    "demand_price_ratio": 0.032
}


# Convert input into DataFrame

input_df = pd.DataFrame([input_data])


# ==============================
# Prediction
# ==============================

prediction = model.predict(input_df)


# ==============================
# Output
# ==============================

print("\n🌾 AgriPredict AI")
print("----------------------------")

print(
    f"Predicted Mandi Price: ₹ {prediction[0]:.2f} / Quintal"
)