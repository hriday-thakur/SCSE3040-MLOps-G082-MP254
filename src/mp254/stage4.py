
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from mp254.data_cleaning import clean_training_data, normalize_seed_variety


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

NUMERIC_FEATURES = [
    "rainfall_mm",
    "fertilizer_kg",
    "sowing_delay_days",
    "irrigation_count",
    "soil_ph",
    "farm_acres"
]

TARGET = "yield_qtl_per_acre"
MODEL_NAME = "mp254-wheat-yield"
EXPERIMENT_NAME = "MP254-Wheat-Yield"
PROMOTION_THRESHOLD = 0.08


def calculate_psi(reference, current, bins=10):
    reference = pd.Series(reference).dropna().astype(float)
    current = pd.Series(current).dropna().astype(float)

    if reference.empty or current.empty:
        raise ValueError("PSI cannot be calculated on empty data")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))

    if len(edges) == 1:
        edges = np.array([-np.inf, edges[0], np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_pct = np.maximum(ref_counts / len(reference), 0.0001)
    cur_pct = np.maximum(cur_counts / len(current), 0.0001)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def should_promote_v2(v1_mae, v2_mae, threshold=PROMOTION_THRESHOLD):
    if v1_mae <= 0:
        return False

    improvement = (v1_mae - v2_mae) / v1_mae
    return improvement >= threshold


def validate_input_files():
    """Validate that all required datasets exist before Stage 4 execution."""
    required_files = [
        "data/raw/train.csv",
        "data/raw/later.csv",
        "data/raw/holdout_features.csv",
    ]

    missing_files = [
        file_path for file_path in required_files
        if not os.path.exists(file_path)
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing required input file(s): "
            + ", ".join(missing_files)
        )


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient()

    validate_input_files()

    os.makedirs("predictions", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_raw = pd.read_csv("data/raw/train.csv")
    later = pd.read_csv("data/raw/later.csv")
    holdout = pd.read_csv("data/raw/holdout_features.csv")
    later = pd.read_csv("data/raw/later.csv")
    holdout = pd.read_csv("data/raw/holdout_features.csv")

    train = clean_training_data(train_raw)
    later = normalize_seed_variety(later)
    holdout = normalize_seed_variety(holdout)

    train_x = train[FEATURES]
    train_y = train[TARGET]

    later = later.sort_values("date").reset_index(drop=True)

    split_index = int(len(later) * 0.70)
    later_train = later.iloc[:split_index].copy()
    later_test = later.iloc[split_index:].copy()

    later_x = later[FEATURES]
    later_y = later[TARGET]

    # Feature drift
    psi_results = {}

    for column in NUMERIC_FEATURES:
        psi_results[column] = calculate_psi(
            train_x[column],
            later[column]
        )

    # Load the current v1 champion before any possible promotion
    v1 = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@champion"
    )

    # Evaluate v1 on all later data
    v1_all_predictions = v1.predict(later_x)
    v1_all_mae = mean_absolute_error(
        later_y,
        v1_all_predictions
    )

    # V1 MAE by tehsil
    tehsil_mae = {}

    for tehsil in sorted(later["tehsil"].unique()):
        mask = later["tehsil"] == tehsil

        tehsil_mae[tehsil] = float(
            mean_absolute_error(
                later_y[mask],
                v1_all_predictions[mask]
            )
        )

    # Evaluate v1 on the final 30%
    test_x = later_test[FEATURES]
    test_y = later_test[TARGET]

    v1_test_predictions = v1.predict(test_x)
    v1_test_mae = mean_absolute_error(
        test_y,
        v1_test_predictions
    )

    # Train v2 on original training data + first 70% of later data
    combined = pd.concat(
        [train, later_train],
        ignore_index=True
    )

    v2 = clone(v1)

    v2.fit(
        combined[FEATURES],
        combined[TARGET]
    )

    v2_test_predictions = v2.predict(test_x)
    v2_test_mae = mean_absolute_error(
        test_y,
        v2_test_predictions
    )

    improvement = (
        (v1_test_mae - v2_test_mae) / v1_test_mae
        if v1_test_mae > 0
        else 0.0
    )

    # Register v2, regardless of promotion decision
    with mlflow.start_run(run_name="v2-retrained"):
        mlflow.log_param("training_rows", len(combined))
        mlflow.log_param("original_training_rows", len(train))
        mlflow.log_param("later_training_rows", len(later_train))
        mlflow.log_param("evaluation_rows", len(later_test))
        mlflow.log_param("features", ",".join(FEATURES))
        mlflow.log_metric("v1_test_mae", v1_test_mae)
        mlflow.log_metric("v2_test_mae", v2_test_mae)
        mlflow.log_metric("improvement_pct", improvement * 100)
        mlflow.log_metric("promotion_threshold_pct", 8.0)

        model_info = mlflow.sklearn.log_model(
            sk_model=v2,
            name="model",
            serialization_format="cloudpickle",
            registered_model_name=MODEL_NAME
        )

    v2_version = str(model_info.registered_model_version)

    # Promote only when improvement is at least 8%
    promoted = should_promote_v2(v1_test_mae, v2_test_mae)

    if promoted:
        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            v2_version
        )
        champion_version = v2_version
    else:
        champion = client.get_model_version_by_alias(
            MODEL_NAME,
            "champion"
        )
        champion_version = champion.version

    # Predict holdout using the final champion
    champion_model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@champion"
    )

    holdout_predictions = champion_model.predict(
        holdout[FEATURES]
    )

    output = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": holdout_predictions
    })

    output.to_csv(
        "predictions/holdout_predictions.csv",
        index=False
    )

    findings = {
        "psi": psi_results,
        "highest_psi_feature": max(
            psi_results,
            key=psi_results.get
        ),
        "v1_mae_all_later": float(v1_all_mae),
        "v1_mae_by_tehsil": tehsil_mae,
        "v1_mae_final_30_percent": float(v1_test_mae),
        "v2_mae_final_30_percent": float(v2_test_mae),
        "v2_improvement_percent": float(improvement * 100),
        "promotion_threshold_percent": 8.0,
        "v2_registered_version": v2_version,
        "v2_promoted": bool(promoted),
        "champion_version": str(champion_version),
        "holdout_prediction_rows": len(output)
    }

    with open("reports/findings.yaml", "w") as file:
        yaml.safe_dump(
            findings,
            file,
            sort_keys=False
        )

    print("\nStage 4 completed")
    print("\nPSI:")
    for feature, value in psi_results.items():
        print(f"{feature}: {value:.4f}")

    print(f"\nV1 MAE on all later data: {v1_all_mae:.4f}")
    print("\nV1 MAE by tehsil:")
    for tehsil, value in tehsil_mae.items():
        print(f"{tehsil}: {value:.4f}")

    print(f"\nV1 final 30% MAE: {v1_test_mae:.4f}")
    print(f"V2 final 30% MAE: {v2_test_mae:.4f}")
    print(f"Improvement: {improvement * 100:.2f}%")
    print(f"V2 promoted: {promoted}")
    print(f"Champion version: {champion_version}")
    print(f"Holdout predictions: {len(output)}")

    print("\nSaved:")
    print("predictions/holdout_predictions.csv")
    print("reports/findings.yaml")


if __name__ == "__main__":
    main()
