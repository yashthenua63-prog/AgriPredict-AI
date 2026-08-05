import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


# Load dataset
data_path = "data/processed/final_dataset.csv"

df = pd.read_csv(data_path)

print("Dataset Loaded")
print(df.head())


# Load model
model_path = "models/versions/agri_price_model.pkl"

model = joblib.load(model_path)

print("\n✅ Model Loaded Successfully")


# Split features and target

X = df.drop("modal_price", axis=1)
y = df["modal_price"]


# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Prediction

predictions = model.predict(X_test)


# Metrics

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)


print("\n📊 Model Performance")
print("-------------------------")
print(f"MAE  : {mae}")
print(f"RMSE : {rmse}")
print(f"R2   : {r2}")


# Cross Validation

cv_score = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="r2"
)


print("\nCross Validation R2 Scores:")
print(cv_score)

print(
    "Average CV Score:",
    cv_score.mean()
)


# Feature Importance

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})


importance = importance.sort_values(
    by="Importance",
    ascending=False
)


print("\n🔥 Feature Importance")
print("-------------------------")
print(importance)


# Save report

with open(
    "reports/model_report.txt",
    "w"
) as file:

    file.write("AgriPredict AI Model Report\n")
    file.write("===========================\n\n")

    file.write(f"MAE : {mae}\n")
    file.write(f"RMSE: {rmse}\n")
    file.write(f"R2  : {r2}\n\n")

    file.write("Feature Importance\n")
    file.write("------------------\n")

    file.write(
        importance.to_string()
    )


print("\n✅ Report Saved Successfully")