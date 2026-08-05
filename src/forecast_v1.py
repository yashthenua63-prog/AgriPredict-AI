import os
import joblib
import pandas as pd
import numpy as np


# ======================================
# PATHS
# ======================================

MODEL_DIR = "models/versions"

DATA_PATH = "data/processed/final_dataset.csv"



# ======================================
# LOAD DATA
# ======================================

df = pd.read_csv(DATA_PATH)



# ======================================
# CROPS
# ======================================

crops = {

    1: "bajra",
    2: "rice"

}



# ======================================
# FORECAST FUNCTION
# ======================================

def forecast_price(crop_id):


    crop_name = crops[crop_id]


    print("\n")
    print("="*50)
    print("🌾 AgriPredict AI Forecast")
    print("="*50)



    # Load model

    model = joblib.load(

        f"{MODEL_DIR}/{crop_name}_price_model.pkl"

    )


    features = joblib.load(

        f"{MODEL_DIR}/{crop_name}_features.pkl"

    )



    # Latest data

    crop_data = df[
        df["crop_id"] == crop_id
    ].copy()



    latest = crop_data.tail(1)



    current_price = latest["modal_price"].values[0]



    # Prediction

    prediction = model.predict(

        latest[features]

    )[0]



    # Price protection

    min_allowed = current_price * 0.85

    max_allowed = current_price * 1.15



    if prediction < min_allowed or prediction > max_allowed:

        prediction = crop_data["rolling_mean_7"].iloc[-1]

        warning = True

    else:

        warning = False



    change = prediction - current_price



    percentage = (

        change/current_price

    )*100



    # ==================================
    # 7 DAY TREND
    # ==================================


    last_prices = crop_data[
        "modal_price"
    ].tail(7)



    trend = (

        last_prices.iloc[-1]
        -
        last_prices.iloc[0]

    )



    if trend > 0:

        trend_status = "Increasing 📈"

    elif trend < 0:

        trend_status = "Decreasing 📉"

    else:

        trend_status = "Stable ➡️"




    # Confidence

    volatility = crop_data[
        "price_volatility"
    ].tail(1).values[0]


    confidence = max(

        0,

        min(

            100,

            100 - (volatility/10)

        )

    )



    print()

    print("Crop :", crop_name.upper())

    print()

    print(
        "Current Price : ₹",
        round(current_price,2)
    )


    print(
        "Tomorrow Prediction : ₹",
        round(prediction,2)
    )


    print(
        "Expected Change : ₹",
        round(change,2)
    )


    print(
        "Change % :",
        round(percentage,2),
        "%"
    )


    print()

    print(
        "7 Day Trend :",
        trend_status
    )


    print(
        "Confidence :",
        round(confidence,2),
        "%"
    )



    if warning:

        print()

        print(
            "⚠️ Prediction adjusted due to uncertainty"
        )



    # ==================================
    # AI DECISION
    # ==================================


    print()

    print("AI Recommendation")

    print("----------------")



    if (

        change > 50

        and confidence > 60

    ):

        print("🟢 WAIT")

        print(
            "Reason: Price expected to rise"
        )


    elif (

        change < -50

        and confidence > 60

    ):

        print("🔴 SELL NOW")

        print(
            "Reason: Price may decrease"
        )


    else:

        print("🟡 HOLD")

        print(
            "Reason: Market uncertain"
        )





# ======================================
# RUN
# ======================================


print("""

Select Crop

1. Bajra 🌾
2. Rice 🍚

""")


choice = int(

    input("Enter choice: ")

)


forecast_price(choice)