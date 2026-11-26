
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from mp254.data_cleaning import (
    correct_fertilizer_units,
    normalize_seed_variety
)


class JsonLogFormatter(logging.Formatter):
    """Format each application log record as one JSON object per line."""

    def format(self, record):
        entry = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in ("event", "prediction"):
            if hasattr(record, field):
                entry[field] = getattr(record, field)
        return json.dumps(entry, ensure_ascii=False)


logger = logging.getLogger("mp254")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="MP254 Wheat Yield Prediction API",
    version="1.0"
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rainfall_mm: float
    fertilizer_kg: float
    sowing_delay_days: int = Field(..., ge=0)
    irrigation_count: int
    soil_ph: float
    farm_acres: float = Field(..., le=20)
    seed_variety: str
    tehsil: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    data = pd.DataFrame([request.model_dump()])

    data = correct_fertilizer_units(data)
    data = normalize_seed_variety(data)

    features = [
        "rainfall_mm",
        "fertilizer_kg",
        "sowing_delay_days",
        "irrigation_count",
        "soil_ph",
        "farm_acres",
        "seed_variety",
        "tehsil"
    ]

    prediction = float(model.predict(data[features])[0])

    logger.info(
        "Prediction completed",
        extra={"event": "prediction", "prediction": prediction},
    )

    return {
        "prediction": prediction
    }
