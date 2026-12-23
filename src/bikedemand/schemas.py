from datetime import datetime

from pydantic import BaseModel, Field


class HistoryPoint(BaseModel):
    timestamp: datetime
    demand: float = Field(ge=0)


class ForecastRequest(BaseModel):
    history: list[HistoryPoint] = Field(min_length=168, max_length=8760)
    horizon: int = Field(default=24, ge=1, le=168)


class ForecastPoint(BaseModel):
    timestamp: datetime
    demand: float


class ForecastResponse(BaseModel):
    horizon: int
    forecasts: list[ForecastPoint]
