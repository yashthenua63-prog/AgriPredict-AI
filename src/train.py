import pandas as pd
import os
import joblib

from xgboost import XGBRegressor

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



DATA_PATH = "data/processed/final_dataset.csv"

MODEL_DIR = "models/versions"

REPORT_DIR = "reports"


os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)



print("="*60)
print("LOADING DATASET")
print("="*60)



df = pd.read_csv(DATA_PATH)


print("Dataset Shape :", df.shape)



crops = {

    1:"bajra",

    2:"rice"

}



for crop_id,crop_name in crops.items():


    print("\n")
    print("="*60)

    print(
        f"TRAINING {crop_name.upper()}"
    )

    print("="*60)



    crop_df = df[
        df["crop_id"] == crop_id
    ].copy()



    print(
        "Samples :",
        len(crop_df)
    )



    # ===============================
    # Features / Target
    # ===============================


    X = crop_df.drop(
        [
            "modal_price",
            "target_price"
        ],
        axis=1
    )


    y = crop_df["target_price"]



    feature_names = X.columns.tolist()



    # save features

    joblib.dump(

        feature_names,

        f"{MODEL_DIR}/{crop_name}_features.pkl"

    )



    # ===============================
    # Train Test Split
    # ===============================


    X_train,X_test,y_train,y_test = train_test_split(

        X,
        y,

        test_size=0.2,

        random_state=42

    )



    # ===============================
    # Model
    # ===============================


    model = XGBRegressor(

        n_estimators=500,

        learning_rate=0.03,

        max_depth=6,

        subsample=0.8,

        colsample_bytree=0.8,

        random_state=42

    )



    print("\nTraining Started...")


    model.fit(

        X_train,

        y_train

    )



    print(
        "Training Completed ✅"
    )



    # ===============================
    # Evaluation
    # ===============================


    pred = model.predict(
        X_test
    )



    mae = mean_absolute_error(
        y_test,
        pred
    )


    rmse = mean_squared_error(
        y_test,
        pred
    )**0.5


    r2 = r2_score(
        y_test,
        pred
    )



    print("\nPerformance")
    print("----------------")

    print(
        "MAE :",
        round(mae,2)
    )

    print(
        "RMSE :",
        round(rmse,2)
    )

    print(
        "R2 :",
        round(r2,4)
    )



    # ===============================
    # Save Model
    # ===============================


    model_path = (

        f"{MODEL_DIR}/{crop_name}_price_model.pkl"

    )


    joblib.dump(

        model,

        model_path

    )



    print("\nModel Saved:")

    print(model_path)



    # Feature importance

    importance = pd.DataFrame({

        "Feature":X.columns,

        "Importance":
        model.feature_importances_

    })


    importance = importance.sort_values(

        "Importance",

        ascending=False

    )


    print("\nTop Features")

    print(
        importance.head(10)
    )



    importance.to_csv(

        f"{REPORT_DIR}/{crop_name}_importance.csv",

        index=False

    )



print("\n")
print("="*60)
print("ALL MODELS TRAINED SUCCESSFULLY 🚀")
print("="*60)