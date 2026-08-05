import pandas as pd
import random
from datetime import datetime, timedelta


crops = {
    "Wheat": (2000, 2600),
    "Rice": (3000, 3800),
    "Potato": (1200, 2200),
    "Mustard": (4500, 6000),
    "Sugarcane": (300, 450)
}

mandis = [
    "Agra",
    "Mathura",
    "Aligarh",
    "Etawah",
    "Kanpur"
]

states = [
    "UP"
]


data = []

start_date = datetime(2021,1,1)


for i in range(2000):

    date = start_date + timedelta(days=i)

    crop = random.choice(list(crops.keys()))
    mandi = random.choice(mandis)

    base_price = random.randint(
        crops[crop][0],
        crops[crop][1]
    )

    arrival = random.randint(500,5000)

    min_temp = random.randint(5,25)
    max_temp = random.randint(20,45)

    rainfall = random.randint(0,200)

    humidity = random.randint(30,90)

    previous_price = base_price + random.randint(-100,100)

    price_7_days_avg = base_price + random.randint(-50,50)

    price_30_days_avg = base_price + random.randint(-80,80)

    festival = random.choice([0,0,0,1])

    demand = random.randint(40,100)


    modal_price = int(
        base_price
        + (demand*2)
        - (arrival*0.05)
        + random.randint(-50,50)
    )


    data.append([
        date.strftime("%Y-%m-%d"),
        crop,
        mandi,
        "UP",
        arrival,
        min_temp,
        max_temp,
        rainfall,
        humidity,
        "Summer",
        previous_price,
        price_7_days_avg,
        price_30_days_avg,
        festival,
        demand,
        modal_price
    ])



columns = [
    "date",
    "crop",
    "mandi",
    "state",
    "arrival_qty",
    "min_temp",
    "max_temp",
    "rainfall",
    "humidity",
    "season",
    "previous_price",
    "price_7_days_avg",
    "price_30_days_avg",
    "festival",
    "market_demand",
    "modal_price"
]


df = pd.DataFrame(
    data,
    columns=columns
)


df.to_csv(
    "training_dataset.csv",
    index=False
)


print("✅ 2000 rows dataset created")
print(df.head())
print(df.shape)