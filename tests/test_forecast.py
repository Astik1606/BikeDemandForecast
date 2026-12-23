import numpy as np
import pandas as pd
import pytest


def test_recursive_forecast_has_requested_horizon(forecaster, synthetic_history):
    result = forecaster.forecast(synthetic_history.iloc[-200:], horizon=6)

    assert len(result) == 6
    assert all(point["demand"] >= 0 for point in result)
    timestamps = pd.to_datetime([point["timestamp"] for point in result])
    assert (timestamps.to_series().diff().dropna() == np.timedelta64(1, "h")).all()


def test_forecast_rejects_gaps(forecaster, synthetic_history):
    history = synthetic_history.iloc[-200:].drop(index=synthetic_history.index[-50])

    with pytest.raises(ValueError, match="without gaps"):
        forecaster.forecast(history, horizon=1)
