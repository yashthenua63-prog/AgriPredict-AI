import pandas as pd
import os


def create_features(input_file, output_file):

    print("=" * 60)
    print("LOADING DATASET")
    print("=" * 60)


    df = pd.read_csv(input_file)


    print("Original Shape :", df.shape)



    # ======================================================
    # Sort Crop Wise + Date Wise
    # ======================================================

    print("\nSorting Dataset...")

    df = df.sort_values(
        [
            "crop_id",
            "year",
            "month",
            "day"
        ]
    ).reset_index(drop=True)



    # ======================================================
    # Lag Features
    # ======================================================

    print("Creating Lag Features...")


    for lag in [1,3,7,15,30]:

        df[f"lag_{lag}"] = (
            df.groupby("crop_id")["modal_price"]
            .shift(lag)
        )



    # ======================================================
    # Moving Average Features
    # ======================================================

    print("Creating Moving Average Features...")


    for window in [7,14,30,60]:

        df[f"rolling_mean_{window}"] = (

            df.groupby("crop_id")["modal_price"]

            .transform(
                lambda x:
                x.rolling(window).mean()
            )

        )



    # ======================================================
    # Volatility
    # ======================================================

    print("Creating Volatility Features...")


    df["price_volatility"] = (

        df.groupby("crop_id")["modal_price"]

        .transform(
            lambda x:
            x.rolling(7).std()
        )

    )



    # ======================================================
    # Momentum
    # ======================================================

    print("Creating Momentum Features...")


    df["price_momentum"] = (

        df["modal_price"]
        -
        df["lag_7"]

    )



    # ======================================================
    # Trend Strength
    # ======================================================


    df["trend_strength"] = (

        df["rolling_mean_7"]

        -
        df["rolling_mean_30"]

    )



    # ======================================================
    # Market Spread
    # ======================================================


    df["market_spread"] = (

        df["max_price"]

        -
        df["min_price"]

    )



    # ======================================================
    # Price Change
    # ======================================================


    df["price_change"] = (

        df.groupby("crop_id")
        ["modal_price"]
        .diff()

    )



    df["price_pct_change"] = (

        df.groupby("crop_id")
        ["modal_price"]
        .pct_change()

    )



    # ======================================================
    # NEW FEATURE
    # Price Level Detection
    # ======================================================


    print("Creating Price Level Feature...")


    def price_category(price):

        if price > 5000:
            return 2       # High Price Market

        elif price > 3000:
            return 1       # Medium Price Market

        else:
            return 0       # Normal Market



    df["price_level"] = (

        df["modal_price"]
        .apply(price_category)

    )



    # ======================================================
    # Forecast Target
    # ======================================================


    print("Creating Forecast Target...")


    df["target_price"] = (

        df.groupby("crop_id")
        ["modal_price"]
        .shift(-1)

    )



    # ======================================================
    # Remove Future Missing Values
    # ======================================================


    df.dropna(
        inplace=True
    )



    # ======================================================
    # Save
    # ======================================================


    df.to_csv(
        output_file,
        index=False
    )



    print("\n")
    print("="*60)
    print("FEATURE ENGINEERING COMPLETED")
    print("="*60)


    print(
        "Final Shape :",
        df.shape
    )


    print("\nColumns")

    print(
        df.columns.tolist()
    )


    print("\nPreview")

    print(
        df.head()
    )




if __name__ == "__main__":


    create_features(

        "data/processed/processed_dataset.csv",

        "data/processed/final_dataset.csv"

    )