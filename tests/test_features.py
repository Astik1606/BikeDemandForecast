import numpy as np

from bikedemand.features import make_features, time_based_split, training_rows


def test_current_target_does_not_leak_into_its_own_features(synthetic_history):
    original = make_features(synthetic_history)
    changed = synthetic_history.copy()
    row = 300
    changed.loc[row, "demand"] = 999999
    modified = make_features(changed)

    columns = [column for column in original.columns if column not in ["timestamp", "demand"]]
    np.testing.assert_allclose(
        original.loc[row, columns].to_numpy(dtype=float),
        modified.loc[row, columns].to_numpy(dtype=float),
    )


def test_time_split_is_ordered(synthetic_history):
    features = training_rows(make_features(synthetic_history))
    train, validation, test = time_based_split(features, 72, 72)

    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()
    assert len(validation) == 72
    assert len(test) == 72


def test_source_data_is_reindexed_to_consecutive_hours(tmp_path):
    from bikedemand.training import load_hourly_demand

    path = tmp_path / "hour.csv"
    path.write_text(
        "dteday,hr,cnt\n2024-01-01,0,5\n2024-01-01,2,7\n"
    )

    result = load_hourly_demand(path)

    assert len(result) == 3
    assert result["demand"].tolist() == [5, 0, 7]
    assert result.attrs["imputed_missing_hours"] == 1
