"""
Pharmaceutical sales forecasting with seasonal ARIMA (SARIMA).

Data: monthly anti-diabetic drug sales in Australia, July 1991 - June 2008
(204 months, millions of AUD). Train on July 1991 - June 2005, then forecast
the 36 held-out months July 2005 - June 2008.

Run:  python sarima_forecast.py
Outputs: figures/ (plots) and results/ (model ranking, forecast table).
"""
import os
import warnings
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX

DATA = os.path.join("data", "pharma_drug_sales.csv")
FIG, RES = "figures", "results"
SEASON = 12          # monthly data, yearly cycle
SPLIT = "2005-06-01" # last training month
BURN = 53            # common likelihood burn-in so every model's AIC scores the same months
GRID = range(4)      # p, q, P, Q each searched over 0-3 (256 models)


def load_sales(path):
    df = pd.read_csv(path)
    df["Month"] = pd.to_datetime(df["Month"])
    return df.set_index("Month")["Sales"].asfreq("MS")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=120)
    plt.close(fig)


def explore(sales):
    """Trend, seasonality and the differencing needed for stationarity."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(sales, label="Monthly sales", alpha=0.7)
    ax.plot(sales.rolling(SEASON, center=True).mean(), label="12-month moving average", lw=2)
    ax.set(title="Monthly anti-diabetic drug sales", xlabel="Year", ylabel="Sales (AUD millions)")
    ax.legend(); ax.grid(True)
    save(fig, "01_series_and_trend.png")

    fig = plot_acf(sales, lags=48, title="ACF of original sales: slow decay (trend), spikes at 12, 24, 36")
    save(fig, "02_acf_original.png")

    diffed = sales.diff().diff(SEASON).dropna()  # d = 1 and D = 1
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(diffed, lags=48, ax=ax[0], title="ACF after first + seasonal difference")
    plot_pacf(diffed, lags=48, ax=ax[1], method="ywm", title="PACF after first + seasonal difference")
    save(fig, "03_acf_pacf_differenced.png")


def fit(train, p, q, P, Q, maxiter=300):
    model = SARIMAX(train, order=(p, 1, q), seasonal_order=(P, 1, Q, SEASON),
                    enforce_stationarity=False, enforce_invertibility=False)
    model.loglikelihood_burn = BURN
    return model.fit(disp=False, maxiter=maxiter)


def grid_search(train):
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p, q, P, Q in product(GRID, repeat=4):
            try:
                res = fit(train, p, q, P, Q)
            except Exception:
                continue
            rows.append(dict(p=p, q=q, P=P, Q=Q, AIC=res.aic, BIC=res.bic,
                             converged=bool(res.mle_retvals.get("converged"))))
    table = pd.DataFrame(rows)
    table = table[table.converged & np.isfinite(table.AIC)].sort_values("AIC").reset_index(drop=True)
    table.to_csv(os.path.join(RES, "sarima_ranking.csv"), index=False)
    return table


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    sales = load_sales(DATA)
    train, test = sales.loc[:SPLIT], sales.loc[SPLIT:].iloc[1:]
    print(f"Train: {len(train)} months | Test: {len(test)} months")

    explore(sales)

    ranking = grid_search(train)
    best = ranking.iloc[0]
    p, q, P, Q = (int(best[k]) for k in "pqPQ")
    print(f"Converged models: {len(ranking)}; best SARIMA({p},1,{q})({P},1,{Q})[{SEASON}] AIC={best.AIC:.3f}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit(train, p, q, P, Q)
    forecast = model.forecast(steps=len(test))
    mse = mean_squared_error(test, forecast)
    mae = mean_absolute_error(test, forecast)
    print(f"Holdout ({len(test)} months): MSE={mse:.3f}  RMSE={np.sqrt(mse):.3f}  MAE={mae:.3f}")

    pd.DataFrame({"actual": test, "forecast": forecast}).to_csv(os.path.join(RES, "forecast_vs_actual.csv"))

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(sales, label="Actual sales")
    ax.plot(forecast, label=f"SARIMA({p},1,{q})({P},1,{Q})[12] forecast", lw=2)
    ax.axvline(test.index[0], color="gray", ls="--", label="Forecast start")
    ax.set(title="36-month holdout forecast vs. actual sales", xlabel="Year", ylabel="Sales (AUD millions)")
    ax.legend(); ax.grid(True)
    save(fig, "04_forecast_vs_actual.png")


if __name__ == "__main__":
    main()
