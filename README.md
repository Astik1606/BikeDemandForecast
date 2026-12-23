# Bike Demand Forecasting API

End-to-end time-series project for hourly bike rental demand. It includes a continuous hourly data pipeline, causal lag and rolling features, chronological validation, a seasonal-naive baseline, LightGBM, recursive multi-step forecasting, FastAPI, Docker, and automated tests.

## Results

The final 720 hours are held out for testing. The preceding 720 hours are used for early stopping. Neither subset is shuffled.

| Model | Test MAE | Test RMSE | Test SMAPE |
|---|---:|---:|---:|
| Seasonal naive, lag 168 | 63.27 | 109.60 | 47.21% |
| LightGBM | **20.20** | **30.87** | **22.24%** |

The full reproducible output is stored in `reports/metrics.json`. Lower values are better. These results are specific to this dataset and split, not a claim of production performance elsewhere.

## Why this is a time-series pipeline

Each prediction uses only information available before the forecast timestamp:

- lag values at 1, 2, 24, 48, and 168 hours;
- rolling mean and standard deviation over 24 and 168 hours, calculated after shifting the target;
- cyclical hour and weekday features;
- month and weekend indicators;
- chronological train, validation, and test periods.

The baseline repeats demand from 168 hours earlier. A useful model should beat this simple weekly-seasonality forecast.

```mermaid
flowchart LR
    A[UCI hourly rentals] --> B[Continuous hourly calendar]
    B --> C[Causal lag and rolling features]
    C --> D[Chronological train and validation]
    D --> E[LightGBM with early stopping]
    E --> F[Untouched final 720-hour test]
    E --> G[Portable model artifact]
    G --> H[Recursive forecast]
    H --> I[FastAPI service]
```

## Data

The project uses the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). Refer to the dataset page for citation and usage terms.

The raw file contains 17,379 rows between the first and last timestamps, while a complete hourly calendar contains 17,544 hours. The pipeline reindexes the series and fills 165 absent hours with zero demand. This is an explicit modelling assumption documented in `reports/metrics.json`, not hidden preprocessing. Missing `casual` and `registered` fields are never used because their sum is the target.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts/download_data.py
python scripts/train.py --config configs/train.json
uvicorn bikedemand.api:app --reload
```

Open `http://127.0.0.1:8000/docs`. Training creates `models/bike_demand.txt`, metrics, and metadata. The model is intentionally generated rather than committed.

## API

`POST /forecast` accepts at least 168 consecutive hourly observations and returns from 1 to 168 recursive forecasts.

A ready-to-use request with real historical observations is included:

```bash
curl -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  -d @examples/request.json
```

Response shape:

```json
{
  "horizon": 1,
  "forecasts": [
    {
      "timestamp": "2013-01-01T00:00:00",
      "demand": 12.34
    }
  ]
}
```

The value above illustrates the schema. `reports/example_forecast.json` contains a verified 24-hour output from the trained model.

Other endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Service and model-file availability |
| GET | `/docs` | Swagger UI |

## Docker

Train locally first, then mount the generated model into the container:

```bash
docker build -t bike-demand-api .
docker run --rm -p 8000:8000 \
  -v "$PWD/models:/app/models" \
  bike-demand-api
```

The image contains only runtime dependencies; source data and tests are excluded from the build context.

## Tests and quality checks

```bash
pytest -q
ruff check src tests scripts
```

Tests cover:

- no leakage from the current target into its own features;
- chronological separation of train, validation, and test;
- restoration of missing hourly timestamps;
- recursive forecast length and non-negative outputs;
- rejection of history gaps;
- API health, forecast, and input validation.

The test suite trains a small synthetic model in a temporary directory, so tests do not require downloading the full dataset or committing a model artifact.

## Configuration

`configs/train.json` controls data paths, validation and test windows, early stopping, learning rate, and the random seed.

```bash
python scripts/train.py --config configs/train.json
# or
bike-demand-train --config configs/train.json
```

## Repository structure

```text
src/bikedemand/       Feature engineering, training, forecasting, and API
configs/train.json   Reproducible training configuration
scripts/             Dataset download and training entry points
tests/               Unit and API tests
examples/            Ready-to-use API request
reports/             Real metrics, metadata, and a verified forecast
models/              Generated model documentation
Dockerfile           Runtime API image
```

## Limitations and next steps

- Future weather is not used because it would require a separate weather forecast.
- Recursive forecasts accumulate errors as the horizon grows.
- Filling absent source hours with zero is an assumption that should be reviewed for another dataset.
- Prediction intervals are not implemented; quantile or conformal forecasting is a logical next step.
- Real deployment needs forecast monitoring, data-quality alerts, and periodic backtesting.
- See `MODEL_CARD.md` for intended use and operational limitations.

## Tech stack

Python, pandas, NumPy, LightGBM, scikit-learn, FastAPI, Pydantic, Docker, pytest, Ruff.
