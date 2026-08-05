import streamlit as st
import pandas as pd
import joblib
import os


# ==============================
# PATH CONFIG (STREAMLIT CLOUD)
# ==============================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


MODEL_DIR = os.path.join(
    BASE_DIR,
    "src",
    "models",
    "versions"
)


DATA_PATH = os.path.join(
    BASE_DIR,
    "src",
    "data",
    "processed",
    "final_dataset.csv"
)


# ==============================
# PAGE CONFIG
# ==============================

st.set_page_config(
    page_title="AgriPredict AI",
    page_icon="🌾",
    layout="wide"
)


# ==============================
# LOAD DATA
# ==============================

@st.cache_data
def load_data():

    return pd.read_csv(DATA_PATH)


df = load_data()



# ==============================
# CROP DETAILS
# ==============================

crops = {
    1: "Bajra 🌾",
    2: "Rice 🍚"
}



# ==============================
# TITLE
# ==============================

st.title("🌾 AgriPredict AI")

st.subheader(
    "AI Based Mandi Price Forecast & Selling Advisor"
)


st.divider()



# ==============================
# CROP SELECT
# ==============================

crop_id = st.selectbox(
    "Select Crop",
    options=[1,2],
    format_func=lambda x:crops[x]
)



crop_name = (
    "bajra"
    if crop_id == 1
    else
    "rice"
)



# ==============================
# LOAD MODEL
# ==============================

@st.cache_resource
def load_model(crop):

    model = joblib.load(
        os.path.join(
            MODEL_DIR,
            f"{crop}_price_model.pkl"
        )
    )


    features = joblib.load(
        os.path.join(
            MODEL_DIR,
            f"{crop}_features.pkl"
        )
    )


    return model, features



model, features = load_model(crop_name)



# ==============================
# LATEST DATA
# ==============================


crop_data = df[
    df["crop_id"] == crop_id
]


latest = crop_data.tail(1)



current_price = float(
    latest["modal_price"].values[0]
)



# ==============================
# 7 DAY FORECAST
# ==============================

input_data = latest[features].copy()


future_prices = []


for i in range(7):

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


    if "lag_1" in input_data.columns:
        input_data["lag_1"] = prediction



# ==============================
# DASHBOARD
# ==============================


st.divider()


col1,col2,col3 = st.columns(3)



with col1:

    st.metric(
        "Current Price",
        f"₹ {round(current_price,2)}"
    )



with col2:

    st.metric(
        "Expected Price",
        f"₹ {max(future_prices)}"
    )



with col3:

    change = (
        max(future_prices)
        -
        current_price
    )


    st.metric(
        "Expected Change",
        f"₹ {round(change,2)}"
    )



# ==============================
# FORECAST TABLE
# ==============================


st.subheader(
    "📈 7 Day Price Forecast"
)


forecast_df = pd.DataFrame(
    {
        "Day":[
            f"Day {i}"
            for i in range(1,8)
        ],

        "Price":future_prices
    }
)


st.table(
    forecast_df
)



# ==============================
# GRAPH
# ==============================


st.line_chart(
    forecast_df.set_index("Day")
)



# ==============================
# TREND ANALYSIS
# ==============================


first = future_prices[0]

last = future_prices[-1]


if last > first:

    trend = "Increasing 📈"

else:

    trend = "Decreasing 📉"



st.subheader(
    "📊 Market Trend"
)


st.info(
    trend
)



# ==============================
# SELLING ADVISOR
# ==============================


st.subheader(
    "🤖 AI Selling Recommendation"
)



best_price = max(
    future_prices
)


profit = (
    best_price
    -
    current_price
)



change_percent = (

    profit/current_price

)*100



if change_percent >= 3:


    st.success(
        f"""
🟢 WAIT

Best Selling Day:
Day {future_prices.index(best_price)+1}

Expected Price:
₹ {best_price}

Expected Profit:
₹ {round(profit,2)}

Reason:
Price increasing trend detected 📈
"""
    )



elif change_percent <= -5:


    st.error(
        """
🔴 SELL NOW

Price may decrease 📉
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
# FOOTER
# ==============================


st.divider()


st.caption(
    "Powered by XGBoost + Machine Learning + AI Forecasting 🌾"
)