import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual) + np.abs(predicted)
    smape = np.mean(
        np.divide(
            2 * np.abs(actual - predicted),
            denominator,
            out=np.zeros_like(actual),
            where=denominator != 0,
        )
    )
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "smape": float(smape),
    }
