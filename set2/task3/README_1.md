# Task 3: Energy Consumption Time Series Forecasting

## Task Objective
Forecast short-term household energy usage using historical time-based patterns.

## Dataset
Household Power Consumption Dataset (`household_power_consumption.csv`, UCI) —
minute-level power readings for a single household over ~2 years.

## Approach
1. Parsed Date + Time into a datetime index and resampled the per-minute data to hourly
   averages (forward-filled the small number of gaps left after resampling).
2. Restricted the analysis to the most recent 60 days for short-term forecasting.
3. Engineered time-based features: hour of day, day of week, weekend flag, plus lag and
   rolling-mean features for the ML model.
4. Held out the last 48 hours as a test set.
5. Trained and compared three forecasting approaches: ARIMA, Prophet, and XGBoost.
6. Evaluated all three using MAE and RMSE, and plotted actual vs forecasted usage.

## Results and Findings
- All three models capture the daily evening peak in household power usage.
- XGBoost achieved the lowest error on this 48-hour test window, likely because it can
  directly use the lag/rolling features, while ARIMA and Prophet only see the time index
  and past values.
- Exact MAE/RMSE values for each model are in the comparison table inside the notebook.

## Files
- `Task3_Energy_Forecasting.ipynb` — full notebook with preprocessing, feature
  engineering, model training, and comparison
- `household_power_consumption.csv` — dataset used
