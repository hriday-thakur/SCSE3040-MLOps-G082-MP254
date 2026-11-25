
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from mp254.data_cleaning import (
    correct_fertilizer_units,
    normalize_seed_variety
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mp254")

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

    logger.info(json.dumps({
        "event": "prediction",
        "prediction": prediction
    }))

    return {
        "prediction": prediction
    }
