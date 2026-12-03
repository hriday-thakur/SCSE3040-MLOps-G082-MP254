"""API request/response contract, JSON logging, and pipeline integration tests."""

import io
import json
import logging

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

import app.main as api
from mp254.preprocessing import create_preprocessor


def _valid_payload(**overrides):
    payload = {
        "rainfall_mm": 661,
        "fertilizer_kg": 85.0,
        "sowing_delay_days": 5,
        "irrigation_count": 2,
        "soil_ph": 7.01,
        "farm_acres": 6.07,
        "seed_variety": "DBW-187",
        "tehsil": "Tehsil West",
    }
    payload.update(overrides)
    return payload


def test_predict_emits_single_json_log_line_without_input_features(monkeypatch):
    class StubModel:
        def predict(self, data):
            return np.array([22.75])

    monkeypatch.setattr(api, "model", StubModel())

    log_stream = io.StringIO()
    temp_handler = logging.StreamHandler(log_stream)
    temp_handler.setFormatter(api.JsonLogFormatter())
    api.logger.addHandler(temp_handler)

    payload = _valid_payload()
    try:
        client = TestClient(api.app)
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.json() == {"prediction": 22.75}
    finally:
        api.logger.removeHandler(temp_handler)

    lines = [line for line in log_stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1

    log_entry = json.loads(lines[0])
    assert log_entry["level"] == "INFO"
    assert log_entry["logger"] == "mp254"
    assert log_entry["message"] == "Prediction completed"
    assert log_entry["event"] == "prediction"
    assert log_entry["prediction"] == 22.75
    assert "timestamp" in log_entry
    for raw_field in payload:
        assert raw_field not in log_entry


@pytest.mark.parametrize(
    "raw_variety,expected_variety",
    [
        (" PBW.", "PBW-343"),
        ("pbw-343 ", "PBW-343"),
        ("dbw.", "DBW-187"),
        (" hd-. ", "HD-2967"),
    ],
)
def test_predict_normalizes_seed_variety_and_keeps_fertilizer_kg_unchanged(
    monkeypatch, raw_variety, expected_variety
):
    captured = {}

    class RecordingModel:
        def predict(self, data):
            captured["columns"] = list(data.columns)
            captured["seed_variety"] = data.iloc[0]["seed_variety"]
            captured["fertilizer_kg"] = float(data.iloc[0]["fertilizer_kg"])
            return np.array([20.0])

    monkeypatch.setattr(api, "model", RecordingModel())
    client = TestClient(api.app)

    response = client.post(
        "/predict",
        json=_valid_payload(
            seed_variety=raw_variety,
            tehsil="Tehsil West",
            fertilizer_kg=95.5,
        ),
    )

    assert response.status_code == 200
    assert captured["columns"] == [
        "rainfall_mm",
        "fertilizer_kg",
        "sowing_delay_days",
        "irrigation_count",
        "soil_ph",
        "farm_acres",
        "seed_variety",
        "tehsil",
    ]
    assert captured["seed_variety"] == expected_variety
    assert captured["fertilizer_kg"] == 95.5


def test_predict_accepts_exact_boundary_values_and_rejects_violations(monkeypatch):
    class StubModel:
        def predict(self, data):
            return np.array([19.5])

    monkeypatch.setattr(api, "model", StubModel())
    client = TestClient(api.app)

    ok_boundary = client.post(
        "/predict",
        json=_valid_payload(farm_acres=20.0, sowing_delay_days=0),
    )
    assert ok_boundary.status_code == 200
    assert ok_boundary.json() == {"prediction": 19.5}

    over_acres = client.post(
        "/predict",
        json=_valid_payload(farm_acres=20.01, sowing_delay_days=0),
    )
    assert over_acres.status_code == 422

    bad_type = client.post(
        "/predict",
        json=_valid_payload(rainfall_mm="not-a-number"),
    )
    assert bad_type.status_code == 422


def test_predict_works_with_temporary_serialized_joblib_pipeline(tmp_path, monkeypatch):
    train_df = pd.DataFrame(
        [
            {
                "rainfall_mm": 500,
                "fertilizer_kg": 70.0,
                "sowing_delay_days": 5,
                "irrigation_count": 2,
                "soil_ph": 6.5,
                "farm_acres": 4.0,
                "seed_variety": "PBW-343",
                "tehsil": "Tehsil North",
            },
            {
                "rainfall_mm": 750,
                "fertilizer_kg": 95.0,
                "sowing_delay_days": 10,
                "irrigation_count": 4,
                "soil_ph": 7.2,
                "farm_acres": 8.0,
                "seed_variety": "DBW-187",
                "tehsil": "Tehsil South",
            },
            {
                "rainfall_mm": 900,
                "fertilizer_kg": 110.0,
                "sowing_delay_days": 15,
                "irrigation_count": 5,
                "soil_ph": 7.6,
                "farm_acres": 12.0,
                "seed_variety": "HD-2967",
                "tehsil": "Tehsil West",
            },
        ]
    )
    targets = np.array([18.0, 22.5, 25.0])

    pipeline = Pipeline(
        [
            ("preprocessor", create_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=5, random_state=42)),
        ]
    )
    pipeline.fit(train_df, targets)

    temp_model_path = tmp_path / "temp_model.joblib"
    joblib.dump(pipeline, temp_model_path)
    loaded_pipeline = joblib.load(temp_model_path)

    monkeypatch.setattr(api, "model", loaded_pipeline)
    client = TestClient(api.app)

    response = client.post("/predict", json=_valid_payload(seed_variety="DBW."))
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"prediction"}
    assert isinstance(body["prediction"], float)
    assert np.isfinite(body["prediction"])
