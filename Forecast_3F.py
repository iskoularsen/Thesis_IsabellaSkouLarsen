import time

from scipy.optimize import minimize
import numpy as np
import pandas as pd
from bisect import bisect_right

##### functions needed ####
from StateSpaceModel_3F import (
    StateSpaceModel_3f,
    kalman_filter_loglik,
    neg_loglik,
)

HORIZONS_MONTHS = {
    "1M": 1,
   # "6M": 6,
   # "1Y": 12,
}

# calibrate the model every year on expanding data, use that last calibrated values as starting values
def calibrate_expanding(params0, t, T, y, t_J, maxiter=500):
    dates = pd.DatetimeIndex(pd.to_datetime(t))
    T = np.asarray(T, dtype="datetime64[ns]")
    y = np.asarray(y, dtype=float)
    t_J = np.asarray(pd.to_datetime(t_J), dtype="datetime64[ns]")
    params0 = np.asarray(params0, dtype=float).copy()

    #defining the windowindex i.e what data do calibrate on
    first_origin = dates.searchsorted(dates[0] + pd.DateOffset(years=5))
    # Window ends: first_origin, +1y, +2y, ... (first trading day on/after each date)
    window_ends = []
    k = 0
    while True:
        end_date = dates[first_origin] + pd.DateOffset(years=k)
        end_idx = dates.searchsorted(end_date)
        if end_idx >= len(dates):  # past the end of the sample
            break
        window_ends.append(end_idx)
        k += 1

    # Calibrate on data from the start up to and including each window end
    params_by_end = {}
    for end_idx in window_ends:
        train = slice(0, end_idx + 1)
        start = time.time()
        objective = lambda p: neg_loglik(p, dates[train].to_numpy("datetime64[ns]"),
                                             T[train], t_J, y[train])
        fit = minimize(objective, x0=params0, method="L-BFGS-B",
                           options={"maxiter": maxiter})
        end = time.time()
        print( (end-start)/60)
        params0 = fit.x  # warm start for the next window
        params_by_end[end_idx] = params0.copy()
        print(dates[end_idx].date(), "done, converged:", fit.success)
    return params_by_end, window_ends

def forecast(t, T, y, t_J,params_by_end, window_ends,horizons=HORIZONS_MONTHS ):
    dates = pd.DatetimeIndex(pd.to_datetime(t))
    T = np.asarray(T, dtype="datetime64[ns]")
    y = np.asarray(y, dtype=float)
    t_J = np.asarray(pd.to_datetime(t_J), dtype="datetime64[ns]")
    records = []
    start_index = window_ends[0]

    for dateidex in range(start_index, len(dates)):
        #expanding window
        train_slice = slice(0, dateidex + 1)
        t_train = dates[train_slice].to_numpy(dtype="datetime64[ns]")
        T_train = T[train_slice]
        y_train = y[train_slice]

        k = bisect_right(window_ends, dateidex) - 1  # last window end <= dateidex
        params = params_by_end[window_ends[k]]
        a0, P0, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(params, t_train, T_train, t_J)
        _, filtered_alpha, *_ = kalman_filter_loglik(y_train, d, Z, Sigma, b, M, Omega, a0, P0)

        for horizon, months in horizons.items():
            target_date = dates[dateidex] + pd.DateOffset(months=months)
            target_idx = dates.searchsorted(target_date, side="left")
            if target_idx >= len(dates):
                continue
            # Include every observed date between origin and target so the
            # model's time-varying transitions (including jumps) are applied.
            path_slice =  slice(dateidex, target_idx + 1)
            t_path = dates[path_slice].to_numpy(dtype="datetime64[ns]")
            T_path = T[path_slice]
            _, _, d_path, Z_path, _, b_path, M_path, _ = StateSpaceModel_3f(params, t_path, T_path, t_J)
            state = filtered_alpha[:, -1].copy()
            for step in range(len(t_path) - 1):
                state = M_path[:, :, step] @ state + b_path[:, step]

            # Conditional mean yield curve at the target date.
            y_hat = d_path[:, -1] + Z_path[:, :, -1] @ state  # loadings at the target

            for j, mat in enumerate(maturities):
                records.append({
                    "origin": dates[dateidex], "target_date": dates[target_idx],
                    "horizon": horizon, "maturity": mat,
                    "forecast": y_hat[j], "actual": y[target_idx, j],
                    "error": y_hat[j] - y[target_idx, j],
                })
    forecasts = pd.DataFrame(records)
    rmse = (forecasts.groupby(["horizon", "maturity"], sort=False)["error"]
            .apply(lambda e: np.sqrt(np.mean(e ** 2)) * 1e4)
            .rename("RMSE_bp").reset_index())
    return forecasts, rmse

start = time.time()
forecasts, rmse= forecast(t, T, y, t_J,params_by_end, window_ends,horizons=HORIZONS_MONTHS )
end = time.time()
print((end-start)/60)

########plotting#######

#####plotting the RMSE across maturitires against how many days since the model has been calibrated
dates = pd.DatetimeIndex(pd.to_datetime(t))
refit_dates = dates[window_ends]

fc = forecasts[forecasts["horizon"] == "1M"].copy()
k = refit_dates.searchsorted(fc["origin"], side="right") - 1
fc["months_since_refit"] = ((fc["origin"] - refit_dates[k]).dt.days // 30).clip(0, 11)

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for ax, m in zip(axes, ["1W", "3M", "1Y"]):
    s = fc[fc["maturity"] == m].groupby("months_since_refit")["error"]
    ax.plot(s.apply(lambda e: np.sqrt(np.mean(e**2)) * 1e4), marker="o")
    ax.set_title(m)
    ax.set_xlabel("Months since recalibration")
axes[0].set_ylabel("RMSE (bp)")
plt.tight_layout()
plt.show()

# plotting the errors across time for specific maturities
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for ax, m in zip(axes, ["1W", "3M", "1Y"]):
    s = fc[fc["maturity"] == m]
    ax.plot(s["origin"], s["error"] * 1e4, lw=0.8)
    for r in refit_dates:
        ax.axvline(r, color="grey", ls="--", lw=0.7)
    ax.set_title(m)
    ax.set_ylabel("Error (bp)")
plt.tight_layout()
plt.show()


def _fit_and_forecast(params0,t_train,T_train,y_train,t_path,T_path,t_J, maxiter=500):
    objective = lambda p: neg_loglik(p, t_train, T_train, t_J, y_train)
    fit = minimize(
        objective,
        x0=params0,
        method="L-BFGS-B",
        options={"maxiter": maxiter},
    )
    params_hat = fit.x
    # Filter using only the training observations.
    a0, P0, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(params_hat, t_train, T_train, t_J)
    _, filtered_alpha, *_ = kalman_filter_loglik( y_train, d, Z, Sigma, b, M, Omega, a0, P0)

    # Rebuild transitions and measurement loadings from the forecast
    # origin through the target date. No future yields are used.
    _, _, d_path, Z_path, _, b_path, M_path, _ = StateSpaceModel_3f(params_hat, t_path, T_path, t_J)

    # Start with the state filtered through the forecast origin, then
    # propagate it without measurement updates to the target date.
    state = filtered_alpha[:, -1].copy()
    for step in range(len(t_path) - 1):
        state = M_path[:, :, step] @ state + b_path[:, step]

    # Conditional mean yield curve at the target date.
    forecast = d_path[:, -1] + Z_path[:, :, -1] @ state
    return params_hat, forecast


#defining traning data and path data
maturities = ["1W", "1M", "3M", "6M", "9M",
        "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]

def rolling_forecast_rmse( t, T, y, t_J, maturities, params0_3f, maxiter=500):
    dates = pd.DatetimeIndex(pd.to_datetime(t))
    T = np.asarray(T, dtype="datetime64[ns]")
    y = np.asarray(y, dtype=float)
    t_J = np.asarray(pd.to_datetime(t_J), dtype="datetime64[ns]")
    maturities = list(maturities)
    records = []
    params_3f = np.asarray(params0_3f, dtype=float).copy()

    # Start only when the data cover a full five-calendar-year calibration window.
    first_origin = dates.searchsorted(dates[0] + pd.DateOffset(years=5))

    for origin_idx in range(first_origin, len(dates)):
        origin_date = dates[origin_idx]
        train_start_date = origin_date - pd.DateOffset(years=5)
        train_start_idx = dates.searchsorted(train_start_date, side="left")

        # Use the trailing five-year window, including the origin observation.
        train_slice = slice(train_start_idx, origin_idx + 1)
        t_train = dates[train_slice].to_numpy(dtype="datetime64[ns]")
        T_train = T[train_slice]
        y_train = y[train_slice]

        for horizon, months in HORIZONS_MONTHS.items():
            target_date = origin_date + pd.DateOffset(months=months)
            target_idx = dates.searchsorted(target_date, side="left")

            # Skip if the sample does not contain an observation at/after the target.
            if target_idx >= len(dates):
                continue

            # Include every observed date between origin and target so the
            # model's time-varying transitions (including jumps) are applied.
            path_slice = slice(origin_idx, target_idx + 1)
            t_path = dates[path_slice].to_numpy(dtype="datetime64[ns]")
            T_path = T[path_slice]

            params_3f, forecast = _fit_and_forecast(
                params0=params_3f,
                t_train=t_train,
                T_train=T_train,
                y_train=y_train,
                t_path=t_path,
                T_path=T_path,
                t_J=t_J,
                maxiter=maxiter,
            )

            actual = y[target_idx]
            for j, maturity in enumerate(maturities):
                records.append({
                    "origin": origin_date,
                    "target_date": dates[target_idx],
                    "horizon": horizon,
                    "maturity": maturity,
                    "forecast": forecast[j],
                    "actual": actual[j],
                    "error": forecast[j] - actual[j],
                })

    forecasts = pd.DataFrame(records)
    if forecasts.empty:
        raise ValueError(
            "No forecasts were produced. Check that the sample spans more than "
            "five years and contains observations at the forecast horizons."
        )

    # Yields are decimals, so multiply by 10,000 to express RMSE in basis points.
    rmse = (
        forecasts.groupby([ "horizon", "maturity"])["error"]
        .apply(lambda e: np.sqrt(np.mean(e**2)) * 10_000)
        .rename("RMSE_bp")
        .reset_index()
    )

    return forecasts, rmse