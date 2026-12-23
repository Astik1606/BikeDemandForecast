# Trained model

Run `make data && make train` to generate:

- `bike_demand.txt` — LightGBM model in portable text format;
- `metrics.json` — chronological validation and test metrics;
- `metadata.json` — feature order and inference constraints.

The generated model is intentionally excluded from Git. Copy `metrics.json` to `reports/` when
publishing a new evaluated model version.
