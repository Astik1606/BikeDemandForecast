# Model card: Hourly Bike Demand

## Purpose

Educational demand forecasting using the UCI Bike Sharing Dataset. The model predicts hourly
rental counts from historical demand and calendar features. It is not intended for safety-critical
decisions.

## Validation

The final 720 observations are held out for testing and the preceding 720 for early stopping.
There is no random shuffle. The source is reindexed to a continuous hourly calendar; 165 absent
hours are filled with zero demand as an explicit modelling assumption. Lag and rolling features
are shifted so the current target cannot leak into its own predictors. A seasonal-naive forecast
using the value from 168 hours earlier is the baseline.

## Limitations

- Weather variables are not used because future weather would require a separate forecast.
- Recursive multi-step forecasts can accumulate errors.
- The dataset covers a specific bike-sharing system and period; results may not transfer.
- Holiday effects and changes in service capacity require additional evaluation.
- Prediction intervals are not yet included.

## Ethical and operational considerations

Demand forecasts can inform inventory and staffing, but real deployment needs monitoring for
seasonality changes, service disruptions, and systematic under-forecasting in peak periods.
