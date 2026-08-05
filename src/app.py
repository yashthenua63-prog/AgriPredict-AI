import streamlit as st
import pandas as pd
import joblib


# ==============================
# CONFIG
# ==============================

st.set_page_config(
    page_title="AgriPredict AI",
    page_icon="🌾",
    layout="wide"
)


MODEL_DIR = "models/versions"
DATA_PATH = "data/processed/final_dataset.csv"


df = pd.read_csv(DATA_PATH)


crops = {
    1: "Bajra 🌾",
    2: "Rice 🍚"
}


# ==============================
# TITLE
# ==============================

st.title("🌾 AgriPredict AI")

st.subheader(
    "AI Based Mandi Price Forecast & Smart Selling Advisor"
)

st.divider()



# ==============================
# SIDEBAR
# ==============================

st.sidebar.header("🌱 Farmer Panel")


crop_id = st.sidebar.selectbox(
    "Select Crop",
    [1,2],
    format_func=lambda x:crops[x]
)


crop_name = (
    "bajra"
    if crop_id == 1
    else "rice"
)



# ==============================
# LOAD MODEL
# ==============================

model = joblib.load(
    f"{MODEL_DIR}/{crop_name}_price_model.pkl"
)


features = joblib.load(
    f"{MODEL_DIR}/{crop_name}_features.pkl"
)



# ==============================
# DATA
# ==============================

crop_data = df[
    df.crop_id == crop_id
]


latest = crop_data.tail(1)


current_price = float(
    latest.modal_price.values[0]
)



# ==============================
# FORECAST
# ==============================

input_data = latest[features].copy()

future_prices=[]


for i in range(7):

    pred = model.predict(
        input_data
    )[0]

    pred = round(float(pred),2)

    future_prices.append(pred)


    if "lag_1" in input_data:

        input_data["lag_1"] = pred



# ==============================
# METRICS
# ==============================

highest_price = max(future_prices)

best_day = (
    future_prices.index(highest_price)+1
)


change = highest_price-current_price


change_percent = (
    change/current_price
)*100



col1,col2,col3,col4 = st.columns(4)


col1.metric(
    "Current Price",
    f"₹ {current_price}"
)


col2.metric(
    "Best Expected Price",
    f"₹ {highest_price}"
)


col3.metric(
    "Expected Profit",
    f"₹ {round(change,2)}"
)


col4.metric(
    "Change %",
    f"{round(change_percent,2)} %"
)



st.divider()



# ==============================
# FORECAST TABLE
# ==============================


st.subheader("📈 7 Day Price Forecast")


forecast_df = pd.DataFrame(
    {
        "Day":[
            f"Day {i}"
            for i in range(1,8)
        ],

        "Predicted Price":[
            f"₹ {x}"
            for x in future_prices
        ]
    }
)


st.table(
    forecast_df
)



# ==============================
# GRAPH
# ==============================


st.subheader(
    "📊 Price Trend"
)


chart_df = pd.DataFrame(
    {
        "Forecast":future_prices
    }
)


st.line_chart(chart_df)



# ==============================
# AI DECISION
# ==============================


st.subheader(
    "🤖 AI Selling Recommendation"
)


if change_percent >= 3:


    st.success(
f"""
🟢 WAIT TO SELL

Best Selling Day:
Day {best_day}

Expected Price:
₹ {highest_price}

Expected Profit:
₹ {round(change,2)}

Reason:
Price increasing trend detected 📈
"""
)


elif change_percent <= -5:


    st.error(
"""
🔴 SELL NOW

Reason:
Price may decrease in coming days 📉
"""
)


else:


    st.warning(
"""
🟡 HOLD

Reason:
Market condition is stable.
"""
)



# ==============================
# MARKET ANALYSIS
# ==============================


st.divider()


st.subheader(
"📊 Market Analytics"
)


a,b,c = st.columns(3)


a.info(
f"""
Average Price

₹ {round(crop_data.modal_price.mean(),2)}
"""
)


b.info(
f"""
Maximum Price

₹ {crop_data.modal_price.max()}
"""
)


c.info(
f"""
Minimum Price

₹ {crop_data.modal_price.min()}
"""
)



# ==============================
# WEATHER
# ==============================


st.subheader(
"🌦️ Current Market Environment"
)


w1,w2,w3 = st.columns(3)


w1.write(
f"🌧️ Rainfall: {latest.rainfall.values[0]}"
)


w2.write(
f"🌡️ Temperature: {latest.temperature.values[0]} °C"
)


w3.write(
f"💧 Humidity: {latest.humidity.values[0]} %"
)



st.divider()


st.caption(
"Powered by XGBoost | AgriPredict AI Prototype"
)