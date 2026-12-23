import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException

from bikedemand.forecast import DemandForecaster
from bikedemand.schemas import ForecastRequest, ForecastResponse

DEFAULT_MODEL_PATH = Path("models/bike_demand.txt")
app = FastAPI(
    title="Bike Demand Forecast API",
    description="Recursive hourly demand forecasts using causal lag features and LightGBM.",
    version="1.0.0",
)


@lru_cache
def get_forecaster():
    model_path = Path(os.getenv("BIKE_MODEL_PATH", DEFAULT_MODEL_PATH))
    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Model not found at {model_path}. Run the training pipeline first.",
        )
    return DemandForecaster(model_path)


@app.get("/", tags=["service"])
def root():
    return {"service": "bike-demand-forecast", "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["service"])
def health():
    model_path = Path(os.getenv("BIKE_MODEL_PATH", DEFAULT_MODEL_PATH))
    return {"status": "ok", "model_available": model_path.exists()}


@app.post("/forecast", response_model=ForecastResponse, tags=["forecast"])
def forecast(
    request: ForecastRequest,
    forecaster: Annotated[DemandForecaster, Depends(get_forecaster)],
):
    history = pd.DataFrame(
        [{"timestamp": point.timestamp, "demand": point.demand} for point in request.history]
    )
    try:
        values = forecaster.forecast(history, request.horizon)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"horizon": request.horizon, "forecasts": values}
