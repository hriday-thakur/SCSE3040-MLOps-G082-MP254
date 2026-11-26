
import json
import logging

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app.main as api


def test_json_log_formatter_outputs_one_json_object():
    record = logging.LogRecord(
        name="mp254",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Prediction completed",
        args=(),
        exc_info=None,
    )
    record.event = "prediction"
    record.prediction = 21.5

    logged_line = api.JsonLogFormatter().format(record)
    parsed = json.loads(logged_line)

    assert parsed["event"] == "prediction"
    assert parsed["prediction"] == 21.5
    assert parsed["message"] == "Prediction completed"


class FakeModel:
    def predict(self, data):
        assert list(data.columns) == [
            "rainfall_mm",
            "fertilizer_kg",
            "sowing_delay_days",
            "irrigation_count",
            "soil_ph",
            "farm_acres",
            "seed_variety",
            "tehsil"
        ]

        assert data.iloc[0]["fertilizer_kg"] == 36
        assert data.iloc[0]["seed_variety"] == "DBW-187"

        return np.array([21.5])


def test_health():
    client = TestClient(api.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_prediction(monkeypatch):
    monkeypatch.setattr(api, "model", FakeModel())

    client = TestClient(api.app)

    payload = {
        "rainfall_mm": 661,
        "fertilizer_kg": 36000,
        "sowing_delay_days": 5,
        "irrigation_count": 2,
        "soil_ph": 7.01,
        "farm_acres": 6.07,
        "seed_variety": "DBW.",
        "tehsil": "Tehsil West"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] == 21.5


def test_farm_acres_limit():
    client = TestClient(api.app)

    payload = {
        "rainfall_mm": 661,
        "fertilizer_kg": 36,
        "sowing_delay_days": 5,
        "irrigation_count": 2,
        "soil_ph": 7.01,
        "farm_acres": 21,
        "seed_variety": "DBW-187",
        "tehsil": "Tehsil West"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_negative_sowing_delay():
    client = TestClient(api.app)

    payload = {
        "rainfall_mm": 661,
        "fertilizer_kg": 36,
        "sowing_delay_days": -1,
        "irrigation_count": 2,
        "soil_ph": 7.01,
        "farm_acres": 6,
        "seed_variety": "DBW-187",
        "tehsil": "Tehsil West"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_field():
    client = TestClient(api.app)

    payload = {
        "rainfall_mm": 661,
        "fertilizer_kg": 36,
        "sowing_delay_days": 5,
        "irrigation_count": 2,
        "soil_ph": 7.01,
        "farm_acres": 6,
        "seed_variety": "DBW-187"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_extra_field():
    client = TestClient(api.app)

    payload = {
        "rainfall_mm": 661,
        "fertilizer_kg": 36,
        "sowing_delay_days": 5,
        "irrigation_count": 2,
        "soil_ph": 7.01,
        "farm_acres": 6,
        "seed_variety": "DBW-187",
        "tehsil": "Tehsil West",
        "date": "2026-09-01"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
