from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bikedemand.features import FEATURE_COLUMNS, make_features


class DemandForecaster:
    def __init__(self, model_path: str | Path):
        self.booster = lgb.Booster(model_file=str(model_path))

    @staticmethod
    def validate_history(history: pd.DataFrame) -> pd.DataFrame:
        if len(history) < 168:
            raise ValueError("At least 168 hourly observations are required")
        if len(history) > 8760:
            raise ValueError("History cannot exceed 8760 observations")
        if history["demand"].isna().any() or (history["demand"] < 0).any():
            raise ValueError("Historical demand values must be non-negative numbers")

        ordered = history.sort_values("timestamp").reset_index(drop=True).copy()
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"])
        differences = ordered["timestamp"].diff().dropna()
        if not (differences == np.timedelta64(1, "h")).all():
            raise ValueError("History must contain consecutive hourly timestamps without gaps")
        return ordered

    def forecast(self, history: pd.DataFrame, horizon: int = 24) -> list[dict]:
        if not 1 <= horizon <= 168:
            raise ValueError("Horizon must be between 1 and 168 hours")
        work = self.validate_history(history)
        forecasts = []

        for _ in range(horizon):
            next_timestamp = work["timestamp"].max() + pd.offsets.Hour(1)
            candidate = pd.DataFrame({"timestamp": [next_timestamp], "demand": [np.nan]})
            extended = pd.concat([work, candidate], ignore_index=True)
            features = make_features(extended).iloc[[-1]]
            value = float(self.booster.predict(features[FEATURE_COLUMNS])[0])
            value = max(0.0, value)
            forecasts.append({"timestamp": next_timestamp, "demand": value})
            work = pd.concat(
                [work, pd.DataFrame({"timestamp": [next_timestamp], "demand": [value]})],
                ignore_index=True,
            )
        return forecasts
