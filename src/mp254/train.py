
import hashlib
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mp254.data_cleaning import clean_training_data
from mp254.preprocessing import create_preprocessor


FEATURES = [
    "rainfall_mm",
    "fertilizer_kg",
    "sowing_delay_days",
    "irrigation_count",
    "soil_ph",
    "farm_acres",
    "seed_variety",
    "tehsil"
]

TARGET = "yield_qtl_per_acre"
MODEL_NAME = "mp254-wheat-yield"


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("MP254-Wheat-Yield")

    df = pd.read_csv("data/raw/train.csv")
    data_sha256 = hashlib.sha256(
        open("data/raw/train.csv", "rb").read()
    ).hexdigest()

    df = clean_training_data(df)

    x = df[FEATURES]
    y = df[TARGET]

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42
    )

    configurations = [
        {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 2}
    ]

    best_mae = float("inf")
    best_model = None
    best_params = None

    for i, params in enumerate(configurations, start=1):
        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", RandomForestRegressor(
                **params,
                random_state=42,
                n_jobs=-1
            ))
        ])

        with mlflow.start_run(run_name=f"v1-config-{i}"):
            pipeline.fit(x_train, y_train)

            predictions = pipeline.predict(x_val)
            mae = mean_absolute_error(y_val, predictions)

            mlflow.log_params(params)
            mlflow.log_metric("validation_mae", mae)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("features", ",".join(FEATURES))
            mlflow.log_param("training_rows", len(x_train))
            mlflow.log_param("validation_rows", len(x_val))
            mlflow.log_param("data_sha256", data_sha256)

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle"
            )

            print(f"Configuration {i}: MAE = {mae:.4f}")

            if mae < best_mae:
                best_mae = mae
                best_model = pipeline
                best_params = params.copy()

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/model.joblib")

    with mlflow.start_run(run_name="v1-best-registered"):
        mlflow.log_params(best_params)
        mlflow.log_metric("validation_mae", best_mae)
        mlflow.log_param("data_sha256", data_sha256)

        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="model",
            serialization_format="cloudpickle",
            registered_model_name=MODEL_NAME
        )

    print("\nBest v1 model")
    print("Parameters:", best_params)
    print(f"Validation MAE: {best_mae:.4f}")
    print("Saved: models/model.joblib")
    print("Registered model:", MODEL_NAME)


if __name__ == "__main__":
    main()
