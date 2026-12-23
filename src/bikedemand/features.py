import numpy as np
import pandas as pd

LAGS = (1, 2, 24, 48, 168)
ROLLING_WINDOWS = (24, 168)
CALENDAR_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dayofweek_sin",
    "dayofweek_cos",
    "month",
    "is_weekend",
]
FEATURE_COLUMNS = [
    *[f"lag_{lag}" for lag in LAGS],
    *[f"rolling_mean_{window}" for window in ROLLING_WINDOWS],
    *[f"rolling_std_{window}" for window in ROLLING_WINDOWS],
    *CALENDAR_FEATURES,
]


def make_features(history: pd.DataFrame) -> pd.DataFrame:
    """Build causal features: every target-derived value is shifted before rolling."""
    required = {"timestamp", "demand"}
    missing = sorted(required - set(history.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if history["timestamp"].duplicated().any():
        raise ValueError("Timestamps must be unique")

    frame = history.sort_values("timestamp").reset_index(drop=True).copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    for lag in LAGS:
        frame[f"lag_{lag}"] = frame["demand"].shift(lag)

    shifted = frame["demand"].shift(1)
    for window in ROLLING_WINDOWS:
        frame[f"rolling_mean_{window}"] = shifted.rolling(window).mean()
        frame[f"rolling_std_{window}"] = shifted.rolling(window).std()

    hour = frame["timestamp"].dt.hour
    dayofweek = frame["timestamp"].dt.dayofweek
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["dayofweek_sin"] = np.sin(2 * np.pi * dayofweek / 7)
    frame["dayofweek_cos"] = np.cos(2 * np.pi * dayofweek / 7)
    frame["month"] = frame["timestamp"].dt.month
    frame["is_weekend"] = (dayofweek >= 5).astype(int)
    return frame


def training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.dropna(subset=[*FEATURE_COLUMNS, "demand"]).reset_index(drop=True)


def time_based_split(frame: pd.DataFrame, validation_hours: int, test_hours: int):
    if validation_hours <= 0 or test_hours <= 0:
        raise ValueError("Validation and test windows must be positive")
    if len(frame) <= validation_hours + test_hours:
        raise ValueError("Not enough observations for the requested time windows")

    test_start = len(frame) - test_hours
    validation_start = test_start - validation_hours
    train = frame.iloc[:validation_start].copy()
    validation = frame.iloc[validation_start:test_start].copy()
    test = frame.iloc[test_start:].copy()
    if not train["timestamp"].max() < validation["timestamp"].min():
        raise ValueError("Train and validation periods overlap")
    if not validation["timestamp"].max() < test["timestamp"].min():
        raise ValueError("Validation and test periods overlap")
    return train, validation, test
