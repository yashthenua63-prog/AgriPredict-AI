import os
import joblib
import pandas as pd
import numpy as np


MODEL_DIR = "models/versions"
DATA_PATH = "data/processed/final_dataset.csv"


df = pd.read_csv(DATA_PATH)


crops = {
    1: "bajra",
    2: "rice"
}



def forecast_price(crop_id):


    crop_name = crops[crop_id]


    print("\n")
    print("="*60)
    print("🌾 AgriPredict AI Forecast")
    print("="*60)



    # Load Model

    model = joblib.load(
        f"{MODEL_DIR}/{crop_name}_price_model.pkl"
    )


    features = joblib.load(
        f"{MODEL_DIR}/{crop_name}_features.pkl"
    )



    # Crop Data

    crop_data = df[
        df["crop_id"] == crop_id
    ].copy()



    latest = crop_data.tail(1)



    current_price = float(
        latest["modal_price"].values[0]
    )



    input_data = latest[features].copy()



    future_prices = []

    previous_predictions = []



    # ==================================
    # 7 Day Recursive Forecast
    # ==================================


    for day in range(7):


        prediction = model.predict(
            input_data
        )[0]


        prediction = round(
            float(prediction),
            2
        )


        future_prices.append(
            prediction
        )


        previous_predictions.append(
            prediction
        )



        # Update lag features


        if "lag_1" in input_data.columns:

            input_data["lag_1"] = prediction



        if "lag_3" in input_data.columns:

            if len(previous_predictions) >= 3:

                input_data["lag_3"] = (
                    previous_predictions[-3]
                )



        if "lag_7" in input_data.columns:

            if len(previous_predictions) >= 7:

                input_data["lag_7"] = (
                    previous_predictions[-7]
                )



        if "rolling_mean_7" in input_data.columns:


            input_data["rolling_mean_7"] = (

                np.mean(
                    future_prices[-7:]
                )

            )




    # ==================================
    # Trend Analysis
    # ==================================


    best_price = max(
        future_prices
    )


    best_day = (

        future_prices.index(best_price)

        + 1

    )


    final_price = future_prices[-1]


    change = (
        final_price-current_price
    )


    change_percent = (

        change/current_price

    )*100



    if final_price > current_price:

        trend = "Increasing 📈"

    else:

        trend = "Decreasing 📉"




    # ==================================
    # Confidence
    # ==================================


    volatility = np.std(
        future_prices
    )


    confidence = (

        100 -
        (volatility/current_price*100)

    )


    confidence = max(
        0,
        min(
            99,
            confidence
        )
    )




    # ==================================
    # Historical Comparison
    # ==================================


    normal_price = float(
        crop_data["rolling_mean_30"].iloc[-1]
    )


    market_difference = (

        (current_price-normal_price)

        /

        normal_price

    )*100




    # ==================================
    # OUTPUT
    # ==================================


    print()

    print(
        "Crop :",
        crop_name.upper()
    )


    print()

    print(
        f"Current Price : ₹ {round(current_price,2)}"
    )



    print("\n7 Day Forecast")
    print("----------------")


    for i,price in enumerate(
        future_prices,
        start=1
    ):

        print(
            f"Day {i} : ₹ {price}"
        )



    print()

    print(
        "Trend :",
        trend
    )


    print(
        f"Expected Change : ₹ {round(change,2)}"
    )


    print(
        f"Change % : {round(change_percent,2)} %"
    )


    print(
        f"Confidence : {round(confidence,2)} %"
    )



    print()

    print("AI Selling Suggestion")
    print("--------------------")



    # ==================================
    # Smart Selling Logic
    # ==================================


    if change_percent >= 3:


        print("🟢 WAIT")

        print(
            f"Best Selling Day : Day {best_day}"
        )


        print(
            f"Expected Price : ₹ {best_price}"
        )


        print(
            f"Expected Profit : ₹ {round(best_price-current_price,2)}"
        )


        print(
            "Reason: Price increasing trend detected 📈"
        )



    elif change_percent <= -5:


        print("🔴 SELL NOW")

        print(
            "Reason: Price expected to decrease 📉"
        )



    elif market_difference > 25:


        print("🟠 CONSIDER SELLING")

        print(
            "Reason: Current price is above normal market range"
        )



    else:


        print("🟡 HOLD")

        print(
            "Reason: Market stable, wait for better price"
        )



    print()

    print("="*60)







print("""
Select Crop

1. Bajra 🌾
2. Rice 🍚

""")


choice = int(
    input("Enter choice: ")
)


forecast_price(choice)