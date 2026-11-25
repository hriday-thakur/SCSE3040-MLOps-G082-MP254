from fastapi import FastAPI
from pydantic import BaseModel, Field
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mp254")

app = FastAPI(
    title="MP254 Wheat Yield Prediction API",
    version="1.0"
)
class PredictionRequest(BaseModel):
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
    prediction = 25.0

    log_data = {
        "event": "prediction",
        "rainfall_mm": request.rainfall_mm,
        "fertilizer_kg": request.fertilizer_kg,
        "prediction": prediction
    }

    logger.info(json.dumps(log_data))

    return {
        "prediction": prediction
    }