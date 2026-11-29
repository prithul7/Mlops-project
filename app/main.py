"""
FastAPI Prediction Service for MP262 - ATM Cash Demand (Surat)
Client: Surat Cooperative Bank
"""

import json
import logging
import os
import sys
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Set up stdout JSON logger as required by Handbook Section 9
logger = logging.getLogger("mp262_service")
logger.setLevel(logging.INFO)
if not logger.handlers:
    stream_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter("%(message)s")
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)


def log_json_prediction(event_type: str, payload: dict, prediction: float | None = None, status_code: int = 200):
    """Outputs a single structured JSON line to stdout."""
    log_record = {
        "event": event_type,
        "status_code": status_code,
        "input": payload,
    }
    if prediction is not None:
        log_record["prediction"] = float(prediction)
    logger.info(json.dumps(log_record))


app = FastAPI(title="ATM Cash Demand Prediction API", version="1.0")

# Model path resolution
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "model.joblib")
model_pipeline = None


def load_model():
    global model_pipeline
    if model_pipeline is None and os.path.exists(MODEL_PATH):
        model_pipeline = joblib.load(MODEL_PATH)
    return model_pipeline


class ATMWithdrawalRequest(BaseModel):
    nearby_shops: int
    days_to_salary: int
    footfall_index: int
    # Client Rule 2: distance_to_market_km below 0 is always a typing mistake. Reject it.
    distance_to_market_km: float = Field(..., ge=0.0, description="Distance to market in km (must be >= 0)")
    # Client Rule 1: avg_ticket_rs above 8500 is impossible for us. Reject it.
    avg_ticket_rs: int = Field(..., le=8500, description="Average withdrawal ticket in rupees (must be <= 8500)")
    other_atms_1km: int
    atm_type: str
    area: str


class PredictionResponse(BaseModel):
    withdrawal_thousand_rs: float


@app.get("/health")
def health():
    """Liveness and readiness health probe."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ATMWithdrawalRequest):
    model = load_model()
    if model is None:
        log_json_prediction("prediction_failed", request.model_dump(), status_code=503)
        raise HTTPException(status_code=503, detail="Model artifact not found or not loaded")

    input_data = pd.DataFrame([request.model_dump()])

    try:
        pred_value = float(model.predict(input_data)[0])
        log_json_prediction("prediction_success", request.model_dump(), prediction=pred_value, status_code=200)
        return PredictionResponse(withdrawal_thousand_rs=round(pred_value, 2))
    except Exception as e:
        log_json_prediction("prediction_error", request.model_dump(), status_code=500)
        raise HTTPException(status_code=500, detail=str(e))
