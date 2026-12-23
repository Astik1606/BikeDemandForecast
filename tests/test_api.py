from fastapi.testclient import TestClient

from bikedemand.api import app, get_forecaster


def test_health():
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_forecast_endpoint(forecaster, synthetic_history):
    app.dependency_overrides[get_forecaster] = lambda: forecaster
    client = TestClient(app)
    history = [
        {"timestamp": point.timestamp.isoformat(), "demand": point.demand}
        for point in synthetic_history.iloc[-168:].itertuples()
    ]

    response = client.post("/forecast", json={"history": history, "horizon": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["horizon"] == 3
    assert len(body["forecasts"]) == 3
    app.dependency_overrides.clear()


def test_invalid_horizon_is_rejected(forecaster, synthetic_history):
    app.dependency_overrides[get_forecaster] = lambda: forecaster
    client = TestClient(app)
    history = [
        {"timestamp": point.timestamp.isoformat(), "demand": point.demand}
        for point in synthetic_history.iloc[-168:].itertuples()
    ]

    response = client.post("/forecast", json={"history": history, "horizon": 169})

    assert response.status_code == 422
    app.dependency_overrides.clear()
