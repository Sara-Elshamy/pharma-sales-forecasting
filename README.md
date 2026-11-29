# Pharmaceutical Sales Forecasting with Seasonal ARIMA

Forecasting 3 years of monthly drug sales with a seasonal ARIMA model chosen from a 256-model search.

## Problem
Monthly anti-diabetic drug sales in Australia (July 1991 to June 2008, 204 months) grow steadily and swing every year, with a sharp January peak and February drop. The goal: train on the first 14 years and forecast the last 3 years (36 months) the model has never seen.

## Approach
1. **Explore:** a 12-month moving average shows a rising trend; the ACF decays slowly with spikes at lags 12, 24 and 36, so the series has a yearly cycle.
2. **Make it stationary:** one ordinary difference (d = 1) plus one seasonal difference at lag 12 (D = 1) remove the trend and the yearly pattern.
3. **Search models:** fit every SARIMA(p,1,q)(P,1,Q)[12] with p, q, P, Q from 0 to 3 (256 models). All models score the same months (common likelihood burn-in) so their AIC values are comparable.
4. **Forecast and evaluate:** refit the lowest-AIC model on the training period and forecast July 2005 to June 2008.

## Results
| | |
|---|---|
| Models converged | 255 of 256 |
| Selected model | SARIMA(2,1,3)(2,1,0)[12], AIC 221.3 |
| 36-month holdout | MSE 7.41, RMSE 2.72, MAE 2.21 (AUD millions) |

The forecast follows the yearly peaks and the upward trend; it underestimates some of the largest late peaks because the seasonal swings keep growing.

## Run it
```bash
pip install -r requirements.txt
python sarima_forecast.py
```
The script writes plots to `figures/` and the model ranking and forecast table to `results/`.

## Data
`data/pharma_drug_sales.csv`: monthly anti-diabetic drug sales (AUD millions) in Australia, from the `a10` dataset used in Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*.

## Tools
Python, pandas, NumPy, statsmodels (SARIMAX), scikit-learn, Matplotlib

---
Built by **Sara Elshamy** (M.S. Data Science, University of Rochester) as part of time series coursework, extended into a standalone project.
