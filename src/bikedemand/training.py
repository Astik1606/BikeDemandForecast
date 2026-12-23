import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from bikedemand.features import FEATURE_COLUMNS, make_features, time_based_split, training_rows
from bikedemand.metrics import regression_metrics


def load_hourly_demand(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = {"dteday", "hr", "cnt"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    timestamp = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    history = pd.DataFrame({"timestamp": timestamp, "demand": raw["cnt"].astype(float)})
    history = history.sort_values("timestamp").set_index("timestamp")
    complete_index = pd.date_range(history.index.min(), history.index.max(), freq="h")
    raw_rows = len(history)
    history = history.reindex(complete_index)
    missing_hours = int(history["demand"].isna().sum())
    history["demand"] = history["demand"].fillna(0)
    history = history.rename_axis("timestamp").reset_index()
    history.attrs["raw_rows"] = raw_rows
    history.attrs["imputed_missing_hours"] = missing_hours
    return history


def train_model(
    data_path: str | Path,
    output_dir: str | Path,
    validation_hours: int = 720,
    test_hours: int = 720,
    num_boost_round: int = 1500,
    early_stopping_rounds: int = 100,
    learning_rate: float = 0.03,
    random_state: int = 42,
) -> dict:
    history = load_hourly_demand(data_path)
    features = training_rows(make_features(history))
    train, validation, test = time_based_split(features, validation_hours, test_hours)

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": learning_rate,
        "num_leaves": 63,
        "max_depth": -1,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "min_data_in_leaf": 30,
        "lambda_l2": 1.0,
        "seed": random_state,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "n_jobs": 4,
    }
    train_set = lgb.Dataset(train[FEATURE_COLUMNS], label=train["demand"])
    validation_set = lgb.Dataset(validation[FEATURE_COLUMNS], label=validation["demand"])
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[validation_set],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(0),
        ],
    )

    validation_prediction = booster.predict(validation[FEATURE_COLUMNS]).clip(min=0)
    test_prediction = booster.predict(test[FEATURE_COLUMNS]).clip(min=0)
    metrics = {
        "validation": {
            "lightgbm": regression_metrics(validation["demand"], validation_prediction),
            "seasonal_naive_lag_168": regression_metrics(
                validation["demand"], validation["lag_168"]
            ),
        },
        "test": {
            "lightgbm": regression_metrics(test["demand"], test_prediction),
            "seasonal_naive_lag_168": regression_metrics(test["demand"], test["lag_168"]),
        },
        "data": {
            "rows": len(history),
            "raw_rows": history.attrs.get("raw_rows", len(history)),
            "imputed_missing_hours": history.attrs.get("imputed_missing_hours", 0),
            "model_rows": len(features),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "train_end": str(train["timestamp"].max()),
            "validation_end": str(validation["timestamp"].max()),
            "test_end": str(test["timestamp"].max()),
        },
        "training": {
            "best_iteration": booster.best_iteration,
            "feature_count": len(FEATURE_COLUMNS),
            "validation_hours": validation_hours,
            "test_hours": test_hours,
            "split_strategy": "chronological_holdout",
        },
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(output_dir / "bike_demand.txt"))
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "feature_columns": FEATURE_COLUMNS,
                "lags": FEATURE_COLUMNS[:5],
                "minimum_history_hours": 168,
                "maximum_horizon_hours": 168,
            },
            indent=2,
        )
        + "\n"
    )
    return metrics
