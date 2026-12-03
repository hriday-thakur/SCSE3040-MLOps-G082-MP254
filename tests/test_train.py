"""Isolated unit tests for mp254.train without modifying committed artifacts."""

import hashlib

import joblib
import mlflow
import mlflow.tracking.fluent
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from mp254 import train


def _make_synthetic_train_csv(n_rows=30):
    """Build a synthetic training DataFrame with realistic MP254 issues."""
    rng = np.random.default_rng(42)
    varieties = ["PBW-343", "DBW-187", "HD-2967", " PBW.", "DBW.", "HD-."]
    tehsils = ["Tehsil North", "Tehsil South", "Tehsil West"]

    rows = []
    for i in range(n_rows):
        tehsil = tehsils[i % len(tehsils)]
        fertilizer = float(60 + (i * 3) % 70)
        if tehsil == "Tehsil West":
            fertilizer *= 1000.0
        rainfall = int(400 + (i * 25) % 600)
        delay = int(i % 20)
        irrigation = int(1 + i % 6)
        soil_ph = round(6.0 + (i % 5) * 0.4, 2)
        farm_acres = round(2.0 + (i % 8) * 1.1, 2)
        target = round(
            12.0 + 0.01 * rainfall + 0.05 * fertilizer / (1000.0 if tehsil == "Tehsil West" else 1.0)
            - 0.1 * delay + 0.5 * irrigation + float(rng.normal(0, 0.2)),
            2,
        )
        rows.append(
            {
                "record_id": f"R{i+1:05d}",
                "date": f"2026-01-{(i % 28) + 1:02d}",
                "rainfall_mm": rainfall,
                "fertilizer_kg": fertilizer,
                "sowing_delay_days": delay,
                "irrigation_count": irrigation,
                "soil_ph": soil_ph,
                "farm_acres": farm_acres,
                "seed_variety": varieties[i % len(varieties)],
                "tehsil": tehsil,
                "yield_from_mandi_receipt": round(target + 0.1, 2),
                "yield_qtl_per_acre": target,
            }
        )

    df = pd.DataFrame(rows)
    # Add 2 exact duplicate rows to verify train.main() runs cleaning before splitting
    return pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)


def test_train_feature_and_target_configuration_excludes_leakage():
    expected_features = [
        "rainfall_mm",
        "fertilizer_kg",
        "sowing_delay_days",
        "irrigation_count",
        "soil_ph",
        "farm_acres",
        "seed_variety",
        "tehsil",
    ]
    assert train.FEATURES == expected_features
    assert train.TARGET == "yield_qtl_per_acre"
    assert train.MODEL_NAME == "mp254-wheat-yield"
    assert "yield_from_mandi_receipt" not in train.FEATURES
    assert "record_id" not in train.FEATURES
    assert "date" not in train.FEATURES
    assert train.TARGET not in train.FEATURES


def test_train_main_logs_runs_registers_model_and_saves_joblib_in_isolation(
    tmp_path, monkeypatch
):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    train_csv_path = raw_dir / "train.csv"

    synthetic_df = _make_synthetic_train_csv(n_rows=30)
    synthetic_df.to_csv(train_csv_path, index=False)
    expected_sha256 = hashlib.sha256(train_csv_path.read_bytes()).hexdigest()

    previous_uri = mlflow.get_tracking_uri()
    previous_registry_uri = mlflow.get_registry_uri()
    previous_experiment_id = mlflow.tracking.fluent._active_experiment_id
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    monkeypatch.chdir(tmp_path)

    try:
        train.main()

        db_path = tmp_path / "mlflow.db"
        model_path = tmp_path / "models" / "model.joblib"

        assert db_path.exists()
        assert model_path.exists()

        client = MlflowClient(tracking_uri=f"sqlite:///{db_path}")
        experiment = client.get_experiment_by_name("MP254-Wheat-Yield")
        assert experiment is not None

        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 4

        run_names = {r.info.run_name for r in runs}
        assert run_names == {
            "v1-config-1",
            "v1-config-2",
            "v1-config-3",
            "v1-best-registered",
        }

        for run in runs:
            assert run.info.status == "FINISHED"
            assert run.data.params["data_sha256"] == expected_sha256
            assert "validation_mae" in run.data.metrics
            assert run.data.metrics["validation_mae"] >= 0.0

        config_runs = [r for r in runs if r.info.run_name.startswith("v1-config-")]
        for run in config_runs:
            logged_features = run.data.params["features"].split(",")
            assert logged_features == train.FEATURES
            assert "yield_from_mandi_receipt" not in logged_features
            assert int(run.data.params["training_rows"]) + int(
                run.data.params["validation_rows"]
            ) == 30

        best_config_run = min(
            config_runs, key=lambda r: r.data.metrics["validation_mae"]
        )
        registered_run = next(
            r for r in runs if r.info.run_name == "v1-best-registered"
        )
        assert np.isclose(
            registered_run.data.metrics["validation_mae"],
            best_config_run.data.metrics["validation_mae"],
        )
        for param_key in ("n_estimators", "max_depth", "min_samples_leaf"):
            assert registered_run.data.params[param_key] == best_config_run.data.params[param_key]

        versions = client.search_model_versions(f"name='{train.MODEL_NAME}'")
        assert len(versions) == 1
        assert str(versions[0].version) == "1"

        loaded_model = joblib.load(model_path)
        sample_input = pd.DataFrame(
            [
                {
                    "rainfall_mm": 650,
                    "fertilizer_kg": 85.0,
                    "sowing_delay_days": 5,
                    "irrigation_count": 3,
                    "soil_ph": 6.8,
                    "farm_acres": 5.0,
                    "seed_variety": "PBW-343",
                    "tehsil": "Tehsil West",
                }
            ]
        )
        pred = loaded_model.predict(sample_input[train.FEATURES])
        assert len(pred) == 1
        assert np.isfinite(pred[0])
    finally:
        mlflow.tracking.fluent._active_experiment_id = previous_experiment_id
        mlflow.set_tracking_uri(previous_uri)
        mlflow.set_registry_uri(previous_registry_uri)
