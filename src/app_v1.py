import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt


# ==============================
# Paths
# ==============================

MODEL_DIR = "models/versions"
DATA_PATH = "data/processed/final_dataset.csv"


df = pd.read_csv(DATA_PATH)


crops = {
    1: "Bajra 🌾",
    2: "Rice 🍚"
}


# ==============================
# Page Config
# ==============================

st.set_page_config(
    page_title="AgriPredict AI",
    page_icon="🌾",
    layout="wide"
)


# ==============================
# Title
# ==============================

st.title("🌾 AgriPredict AI")
st.subheader(
    "AI Based Mandi Price Forecast & Selling Advisor"
)


st.divider()



# ==============================
# Crop Selection
# ==============================

crop_id = st.selectbox(
    "Select Crop",
    options=[1,2],
    format_func=lambda x:crops[x]
)


crop_name = (
    "bajra"
    if crop_id==1
    else
    "rice"
)



# ==============================
# Load Model
# ==============================

model = joblib.load(
    f"{MODEL_DIR}/{crop_name}_price_model.pkl"
)


features = joblib.load(
    f"{MODEL_DIR}/{crop_name}_features.pkl"
)



# ==============================
# Latest Data
# ==============================

crop_data = df[
    df["crop_id"]==crop_id
]


latest = crop_data.tail(1)



current_price = float(
    latest["modal_price"].values[0]
)



# ==============================
# Forecast
# ==============================


input_data = latest[features].copy()


future_prices=[]


for i in range(7):

    prediction = model.predict(
        input_data
    )[0]


    prediction=float(
        round(prediction,2)
    )


    future_prices.append(
        prediction
    )


    if "lag_1" in input_data:

        input_data["lag_1"]=prediction




# ==============================
# Dashboard Cards
# ==============================


col1,col2,col3 = st.columns(3)


with col1:

    st.metric(
        "Current Price",
        f"₹ {current_price}"
    )


with col2:

    st.metric(
        "7 Day Expected Price",
        f"₹ {max(future_prices)}"
    )


with col3:

    profit=max(future_prices)-current_price

    st.metric(
        "Expected Change",
        f"₹ {round(profit,2)}"
    )



st.divider()



# ==============================
# Chart
# ==============================


st.subheader(
    "📈 7 Day Price Forecast"
)


chart_data=pd.DataFrame(
    {
        "Day":[
            f"Day {i}"
            for i in range(1,8)
        ],

        "Price":future_prices
    }
)


st.line_chart(
    chart_data.set_index("Day")
)



# ==============================
# AI Recommendation
# ==============================


st.subheader(
    "🤖 AI Selling Recommendation"
)


change_percent=(

    (max(future_prices)-current_price)

    /

    current_price

)*100



if change_percent >=3:

    st.success(
        f"""
        🟢 WAIT

        Price may increase.

        Best Selling Price:
        ₹{max(future_prices)}

        Expected Profit:
        ₹{round(max(future_prices)-current_price,2)}
        """
    )


elif change_percent <=-5:


    st.error(
        """
        🔴 SELL NOW

        Price may decrease.
        """
    )


else:

    st.warning(
        """
        🟡 HOLD

        Market is stable.
        """
    )



# ==============================
# Market Info
# ==============================


st.divider()


st.subheader(
    "📊 Market Information"
)


avg_price = crop_data[
    "modal_price"
].mean()



c1,c2=st.columns(2)


with c1:

    st.write(
        "Average Market Price"
    )

    st.info(
        f"₹ {round(avg_price,2)}"
    )


with c2:

    difference=current_price-avg_price

    st.write(
        "Current Price Difference"
    )

    st.info(
        f"₹ {round(difference,2)}"
    )



st.caption(
    "Powered by XGBoost + AI Forecasting"
)