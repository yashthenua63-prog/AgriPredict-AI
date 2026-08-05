import os
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ======================================================
# Paths
# ======================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA = os.path.join(BASE_DIR, "data", "raw", "training_dataset.csv")

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

OUTPUT_DATA = os.path.join(PROCESSED_DIR, "processed_dataset.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models", "versions")
os.makedirs(MODEL_DIR, exist_ok=True)

# ======================================================
# Load Dataset
# ======================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

df = pd.read_csv(RAW_DATA)

print("\nOriginal Shape :", df.shape)
print(df.head())

# ======================================================
# Date Processing
# ======================================================

print("\nProcessing Date Column...")

df["date"] = pd.to_datetime(df["date"])

# IMPORTANT: Time-series ke liye date ke hisaab se sort
df = df.sort_values("date").reset_index(drop=True)

# Date Features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
df["quarter"] = df["date"].dt.quarter

# ======================================================
# Missing Values
# ======================================================

print("Handling Missing Values...")

df["festival"] = df["festival"].fillna("No_Festival")

# ======================================================
# Boolean Encoding
# ======================================================

df["is_holiday"] = df["is_holiday"].astype(int)

# ======================================================
# Label Encoding
# ======================================================

print("Encoding Categorical Columns...")

encoders = {}

categorical_columns = [
    "season",
    "festival",
    "day_of_week"
]

for col in categorical_columns:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(df[col])

    encoders[col] = encoder

    joblib.dump(
        encoder,
        os.path.join(MODEL_DIR, f"{col}_encoder.pkl")
    )

print("Encoders Saved Successfully.")

# ======================================================
# Forecasting Check
# ======================================================

print("\nFirst 5 Dates")
print(df[["date", "modal_price"]].head())

print("\nLast 5 Dates")
print(df[["date", "modal_price"]].tail())

# ======================================================
# Drop Date
# ======================================================

df.drop(columns=["date"], inplace=True)

# ======================================================
# Save Dataset
# ======================================================

df.to_csv(OUTPUT_DATA, index=False)

print("\nProcessed Dataset Saved Successfully")
print(OUTPUT_DATA)

print("\nFinal Shape")
print(df.shape)

print("\nColumns")
print(df.columns.tolist())

print("\nPreview")
print(df.head())

print("=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)