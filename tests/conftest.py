import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from bikedemand.features import FEATURE_COLUMNS, make_features, training_rows
from bikedemand.forecast import DemandForecaster


@pytest.fixture(scope="session")
def synthetic_history():
    rng = np.random.default_rng(42)
    timestamp = pd.date_range("2024-01-01", periods=600, freq="h")
    hour = timestamp.hour
    demand = 30 + 15 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 2, len(timestamp))
    return pd.DataFrame({"timestamp": timestamp, "demand": np.clip(demand, 0, None)})


@pytest.fixture(scope="session")
def forecaster(tmp_path_factory, synthetic_history):
    features = training_rows(make_features(synthetic_history))
    dataset = lgb.Dataset(features[FEATURE_COLUMNS], label=features["demand"])
    booster = lgb.train(
        {"objective": "regression", "verbosity": -1, "num_leaves": 15, "seed": 42},
        dataset,
        num_boost_round=30,
    )
    model_path = tmp_path_factory.mktemp("model") / "model.txt"
    booster.save_model(str(model_path))
    return DemandForecaster(model_path)
