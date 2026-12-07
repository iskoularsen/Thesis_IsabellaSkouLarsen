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
   # "1M": 1,
    "6M": 6,
   # "1Y": 12,
}
params0 = np.array([0.4083, -5.4323, 0.3059, 0.2, -5.7018, -6.1787, 10.8253, -7.5671, 0, 0])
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

params_by_end, window_ends = calibrate_expanding(params0, t, T, y, t_J, maxiter=500)

# ---------- 1) Parameter estimates: one row per calibration window ----------
dates_idx = pd.DatetimeIndex(pd.to_datetime(t))

param_rows = []
for end_idx in window_ends:
    p = params_by_end[end_idx]
    row = {"window_end_idx": end_idx,
           "window_end_date": dates_idx[end_idx].date()}
    row.update({f"param_{i}": val for i, val in enumerate(p)})
    param_rows.append(row)

params_df = pd.DataFrame(param_rows)
params_df.to_csv("parameter_estimates.csv", index=False)
print("Saved parameter_estimates.csv with shape", params_df.shape)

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
            path_slice =  slice(dateidex, target_idx + 1)
            t_path = dates[path_slice].to_numpy(dtype="datetime64[ns]")
            T_path = T[path_slice]
            _, _, d_path, Z_path, _, b_path, M_path, _ = StateSpaceModel_3f(params, t_path, T_path, t_J)
            state = filtered_alpha[:, -1].copy()
            for step in range(len(t_path) - 1):
                state = M_path[:, :, step] @ state + b_path[:, step]

            y_hat = d_path[:, -1] + Z_path[:, :, -1] @ state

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


####test###
def forecast_new(t, T, y, t_J, params_by_end, window_ends, maturity_labels,
             horizons=HORIZONS_MONTHS):
    dates = pd.DatetimeIndex(pd.to_datetime(t))
    t_all = dates.to_numpy(dtype="datetime64[ns]")
    T = np.asarray(T, dtype="datetime64[ns]")
    y = np.asarray(y, dtype=float)
    t_J = np.asarray(pd.to_datetime(t_J), dtype="datetime64[ns]")
    n, p = y.shape
    assert len(maturity_labels) == p, f"{len(maturity_labels)} labels but y has {p} columns"
    window_ends = list(window_ends)

    # target index for every origin and horizon (vectorised)
    target_idx = {h: dates.searchsorted(dates + pd.DateOffset(months=m), side="left")
                  for h, m in horizons.items()}

    origin_out, target_out, horizon_out, yhat_out = [], [], [], []

    for k, we in enumerate(window_ends):
        first = we
        last = window_ends[k + 1] if k + 1 < len(window_ends) else n   # origins using this parameter set
        if first >= n:
            break
        params = params_by_end[we]

        # matrices and filter up to the furthest target needed by these origins
        furthest = max(min(target_idx[h][last - 1], n - 1) for h in horizons)
        end = max(furthest, last - 1) + 1
        a0, P0, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(params, t_all[:end], T[:end], t_J)
        _, filtered_alpha, *_ = kalman_filter_loglik(y[:end], d, Z, Sigma, b, M, Omega, a0, P0)

        for i in range(first, last):
            # horizons with a target inside the sample, grouped by target index
            want = {}
            for h in horizons:
                ti = target_idx[h][i]
                if ti < n:
                    want.setdefault(ti, []).append(h)
            if not want:
                continue

            state = filtered_alpha[:, i].copy()
            max_t = max(want)
            for j in range(i, max_t + 1):
                if j in want:
                    y_hat = d[:, j] + Z[:, :, j] @ state
                    for h in want[j]:
                        origin_out.append(i); target_out.append(j)
                        horizon_out.append(h); yhat_out.append(y_hat)
                if j < max_t:
                    state = M[:, :, j] @ state + b[:, j]


    yhat = np.vstack(yhat_out)
    assert yhat.shape[1] == p
    origin_out, target_out = np.asarray(origin_out), np.asarray(target_out)
    R = len(origin_out)

    forecasts = pd.DataFrame({
        "origin": np.repeat(dates[origin_out].values, p),
        "target_date": np.repeat(dates[target_out].values, p),
        "horizon": np.repeat(horizon_out, p),
        "maturity": np.tile(maturity_labels, R),
        "forecast": yhat.ravel(),
        "actual": y[target_out].ravel(),
    })
    forecasts["error"] = forecasts["forecast"] - forecasts["actual"]
    forecasts = forecasts.sort_values(["horizon", "origin"], kind="stable").reset_index(drop=True)

    rmse = (forecasts.groupby(["horizon", "maturity"], sort=False)["error"]
            .apply(lambda e: np.sqrt(np.mean(e ** 2)) * 1e4)
            .rename("RMSE_bp").reset_index())
    return forecasts, rmse
labels_17 = ["ON", "TN", "1W", "1M", "3M", "6M", "9M",
             "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]
HORIZONS_MONTHS = {
   # "1M": 1,
   # "6M": 6,
    "1Y": 12,
}
new_fc_1M, new_rmse_1M = forecast_new(t, T, y, t_J, params_by_end, window_ends, labels_17, HORIZONS_MONTHS)
new_fc_6M, new_rmse_6M = forecast_new(t, T, y, t_J, params_by_end, window_ends, labels_17, HORIZONS_MONTHS)
new_fc_1Y, new_rmse_1Y = forecast_new(t, T, y, t_J, params_by_end, window_ends, labels_17, HORIZONS_MONTHS)
new_fc_1M.to_csv("forecasts_1M.csv", index=False)
new_rmse_1M.to_csv("forecasts_rmse_1M.csv", index=False)



maturities = ["1W", "1M", "3M", "6M", "9M",
        "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]
start = time.time()
forecasts_1Y, rmse_1Y= forecast(t, T, y, t_J,params_by_end, window_ends,horizons=HORIZONS_MONTHS )
end = time.time()
print((end-start)/60)
forecasts_1Y.to_csv("forecasts_1Y.csv", index=False)
rmse_1Y.to_csv("forecasts_rmse_1Y.csv", index=False)

########## for the AFNS ############
N_PARAMS_AFNS = {"independent": 11, "correlated": 20}
p0_ind = np.array([-0.515001, -2.505926, -1.554003, 0.209450, 0.0710, -0.0282,
                   -0.0093, -5.278515, -4.509860, -3.634391, -7.600902])
def calibrate_expanding_AFNS(params0, t, T, y, t_J, maxiter=500, Modeltype = 'independent'):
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
        objective = lambda p: negloglik_AFNS(p, y[train], dates[train].to_numpy("datetime64[ns]"),
                                             T[train], Modeltype)
        fit = minimize(objective, x0=params0, method="L-BFGS-B",
                           options={"maxiter": maxiter})
        end = time.time()
        print( (end-start)/60)
        params0 = fit.x  # warm start for the next window
        params_by_end[end_idx] = params0.copy()
        print(dates[end_idx].date(), "done, converged:", fit.success)
    return params_by_end, window_ends

params_by_end_AFNS, window_ends_AFNS  = calibrate_expanding_AFNS(p0_ind, t, T, y, t_J, maxiter=500, Modeltype = 'independent')
dates_idx = pd.DatetimeIndex(pd.to_datetime(t))
param_rows_AFNS = []
for end_idx in window_ends:
    p = params_by_end_AFNS[end_idx]
    row = {"window_end_idx": end_idx,
           "window_end_date": dates_idx[end_idx].date()}
    row.update({f"param_{i}": val for i, val in enumerate(p)})
    param_rows_AFNS.append(row)

params_df_AFNS = pd.DataFrame(param_rows_AFNS)
params_df_AFNS.to_csv("parameter_estimates_AFNS.csv", index=False)
print("Saved parameter_estimates.csv with shape", params_df_AFNS.shape)

#read csv file
params_df_AFNS = pd.read_csv("parameter_estimates_AFNS.csv", parse_dates=["window_end_date"])
param_cols = [c for c in params_df_AFNS.columns if c.startswith("param_")]
window_ends_AFNS = params_df_AFNS["window_end_idx"].astype(int).tolist()
params_by_end_AFNS = {
    int(e): row
    for e, row in zip(params_df_AFNS["window_end_idx"],
                      params_df_AFNS[param_cols].to_numpy())
}

def forecast_AFNS(t, T, y, t_J,params_by_end, window_ends,horizons=HORIZONS_MONTHS , Modeltype="independent"):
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
        a_int, Sigma_int, A, B, H, b, M , Omega = StateSpacemodel_AFNS(params, t_train, T_train, Modeltype)
        _, filtered_alpha, *_ = kalman_filter_loglik(y_train, A, B, H, b, M, Omega, a_int, Sigma_int)

        for horizon, months in horizons.items():
            target_date = dates[dateidex] + pd.DateOffset(months=months)
            target_idx = dates.searchsorted(target_date, side="left")
            if target_idx >= len(dates):
                continue
            # Include every observed date between origin and target so the
            path_slice =  slice(dateidex, target_idx + 1)
            t_path = dates[path_slice].to_numpy(dtype="datetime64[ns]")
            T_path = T[path_slice]
            _, _, d_path, Z_path, _, b_path, M_path, _ =  StateSpacemodel_AFNS(params, t_path, T_path, Modeltype)
            state = filtered_alpha[:, -1].copy()
            for step in range(len(t_path) - 1):
                state = M_path[:, :, step] @ state + b_path[:, step]

            y_hat = d_path[:, -1] + Z_path[:, :, -1] @ state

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
def forecast_AFNS_new(t, T, y, t_J, params_by_end, window_ends, maturity_labels,
                      horizons=HORIZONS_MONTHS, Modeltype="independent"):
    dates = pd.DatetimeIndex(pd.to_datetime(t))
    t_all = dates.to_numpy(dtype="datetime64[ns]")
    T = np.asarray(T, dtype="datetime64[ns]")
    y = np.asarray(y, dtype=float)
    n, p = y.shape
    assert len(maturity_labels) == p, f"{len(maturity_labels)} labels but y has {p} columns"
    window_ends = list(window_ends)

    # target index for every origin and horizon (vectorised)
    target_idx = {h: dates.searchsorted(dates + pd.DateOffset(months=mo), side="left")
                  for h, mo in horizons.items()}

    origin_out, target_out, horizon_out, yhat_out = [], [], [], []

    for k, we in enumerate(window_ends):
        first = we
        last = window_ends[k + 1] if k + 1 < len(window_ends) else n   # origins using this parameter set
        if first >= n:
            break
        params = params_by_end[we]

        # matrices and filter once per parameter set, up to the furthest target needed
        furthest = max(min(target_idx[h][last - 1], n - 1) for h in horizons)
        end = max(furthest, last - 1) + 1
        a_int, Sigma_int, A, B, H, b, M, Omega = StateSpacemodel_AFNS(params, t_all[:end], T[:end], Modeltype)
        _, filtered_alpha, *_ = kalman_filter_loglik(y[:end], A, B, H, b, M, Omega, a_int, Sigma_int)

        for i in range(first, last):
            # horizons with a target inside the sample, grouped by target index
            want = {}
            for h in horizons:
                ti = target_idx[h][i]
                if ti < n:
                    want.setdefault(ti, []).append(h)
            if not want:
                continue

            state = filtered_alpha[:, i].copy()
            max_t = max(want)
            for j in range(i, max_t + 1):
                if j in want:
                    y_hat = A[:, j] + B[:, :, j] @ state
                    for h in want[j]:
                        origin_out.append(i); target_out.append(j)
                        horizon_out.append(h); yhat_out.append(y_hat)
                if j < max_t:
                    state = M[:, :, j] @ state + b[:, j]

    yhat = np.vstack(yhat_out)
    assert yhat.shape[1] == p
    origin_out, target_out = np.asarray(origin_out), np.asarray(target_out)
    R = len(origin_out)

    forecasts = pd.DataFrame({
        "origin": np.repeat(dates[origin_out].values, p),
        "target_date": np.repeat(dates[target_out].values, p),
        "horizon": np.repeat(horizon_out, p),
        "maturity": np.tile(maturity_labels, R),
        "forecast": yhat.ravel(),
        "actual": y[target_out].ravel(),
    })
    forecasts["error"] = forecasts["forecast"] - forecasts["actual"]
    forecasts = forecasts.sort_values(["horizon", "origin"], kind="stable").reset_index(drop=True)

    rmse = (forecasts.groupby(["horizon", "maturity"], sort=False)["error"]
            .apply(lambda e: np.sqrt(np.mean(e ** 2)) * 1e4)
            .rename("RMSE_bp").reset_index())
    return forecasts, rmse

#test##

fc_AFNS_6M, rmse_AFNS_6M = forecast_AFNS_new(t, T, y, t_J, params_by_end_AFNS, window_ends_AFNS,
                                       labels_17, horizons=HORIZONS_MONTHS,Modeltype="independent")
fc_AFNS_1Y, rmse_AFNS_1Y = forecast_AFNS_new(t, T, y, t_J, params_by_end_AFNS, window_ends_AFNS,
                                       labels_17, horizons=HORIZONS_MONTHS,Modeltype="independent")
fc_AFNS_1M, rmse_AFNS_1M = forecast_AFNS_new(t, T, y, t_J, params_by_end_AFNS, window_ends_AFNS,
                                       labels_17, horizons=HORIZONS_MONTHS,Modeltype="independent")
fc_AFNS_1Y.to_csv("forecasts_1Y_AFNS.csv", index=False)
rmse_AFNS_1Y.to_csv("forecasts_rmse_1Y_AFNS.csv", index=False)

maturities = ["1W", "1M", "3M", "6M", "9M",
        "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]
HORIZONS_MONTHS = { #"1M": 1,#
     "6M": 6 #,
    #"1Y": 12,
}
start = time.time()
forecasts_1Y_AFNS, rmse_1Y_AFNS= forecast_AFNS(t, T, y, t_J,params_by_end_AFNS, window_ends_AFNS,horizons=HORIZONS_MONTHS,Modeltype="independent" )
end = time.time()
print((end-start)/60)
forecasts_1Y_AFNS.to_csv("forecasts_1Y_AFNS.csv", index=False)
rmse_1Y_AFNS.to_csv("forecasts_rmse_1Y_AFNS.csv", index=False)

############################################################
###################### DIEBOL - MARIANO test ###############
############################################################
fc_model = pd.concat([new_fc_1M, new_fc_6M, new_fc_1Y], ignore_index=True)
fc_afns = pd.concat([fc_AFNS_1M, fc_AFNS_6M, fc_AFNS_1Y], ignore_index=True)

# merge forecasts made on the same day, for the same horizon and maturity
dm_join = fc_model.merge(fc_afns[["origin", "horizon", "maturity", "forecast", "actual"]],
                         on=["origin", "horizon", "maturity"], how="inner",
                         suffixes=("", "_AFNS"))
assert (dm_join["actual"] - dm_join["actual_AFNS"]).abs().max() < 1e-10   # same realised yields
print(dm_join.groupby("horizon").size())

# horizon in observation steps (business days), measured from the data
pos = pd.Series(np.arange(len(t)), index=pd.DatetimeIndex(pd.to_datetime(t)))
dm_join["steps"] = pos[dm_join["target_date"]].values - pos[dm_join["origin"]].values
steps_h = dm_join.groupby("horizon")["steps"].median().round().astype(int).to_dict()
print(steps_h)

# Diebold-Mariano test per horizon and maturity
from statsmodels.tsa.stattools import diebold_mariano_test
dm_results = []
for (h, mat), g in dm_join.groupby(["horizon", "maturity"], sort=False):
    g = g.sort_values("origin")
    res = diebold_mariano_test(g["actual"], g["forecast"], g["forecast_AFNS"],
                               criterion="mse", horizon=steps_h[h],
                               lags=steps_h[h] - 1, harvey_adj=True)
    dm_results.append({
        "horizon": h, "maturity": mat,
        "RMSFE_model": np.sqrt(np.mean((g["forecast"] - g["actual"])**2)) * 1e4,
        "RMSFE_AFNS": np.sqrt(np.mean((g["forecast_AFNS"] - g["actual"])**2)) * 1e4,
        "DM": res.statistic, "p_value": res.pvalue, "N": len(g),
    })

dm_results = pd.DataFrame(dm_results)

############################################################
########### SEPERATING THE FORECAST, W AND WO JUMPS ########
############################################################

#------ raw data, begining of the maintaince period
raw_ECB_meetings = pd.read_excel("data.xlsx", sheet_name="ECB_scheduel")
ECB_meeting = raw_ECB_meetings.iloc[:,0]
MP_period_dates = raw_ECB_meetings.iloc[:,1]

# --- Clean and sort the maintenance-period start dates ---
mp_starts = (pd.to_datetime(MP_period_dates, errors="coerce")
               .dropna()
               .drop_duplicates()
               .sort_values()
               .to_numpy(dtype="datetime64[ns]"))

# --- Count MP starts in the window (origin, target_date] ---
def add_mp_flag(forecasts, mp_starts):
    df = forecasts.copy()
    origin = df["origin"].to_numpy(dtype="datetime64[ns]")
    target = df["target_date"].to_numpy(dtype="datetime64[ns]")

    # number of MP starts <= date, so the difference = starts in (origin, target]
    n_before_target = np.searchsorted(mp_starts, target, side="right")
    n_before_origin = np.searchsorted(mp_starts, origin, side="right")

    df["n_new_MP"] = n_before_target - n_before_origin
    df["new_MP_in_window"] = df["n_new_MP"] > 0
    # first MP start inside the window (NaT if none) – handy for checks
    idx = n_before_origin
    first = np.full(len(df), np.datetime64("NaT"), dtype="datetime64[ns]")
    mask = df["new_MP_in_window"].to_numpy()
    first[mask] = mp_starts[idx[mask]]
    df["first_new_MP"] = first
    return df

# --- import forecast ---
forecasts_1M = pd.read_csv("forecasts_1M.csv", parse_dates=["origin", "target_date"])
forecasts_1M_flaged = add_mp_flag(forecasts_1M, mp_starts)
forecasts_1M_flaged_2 = forecasts_1M_flaged[forecasts_1M_flaged['origin'].dt.year > 2014]

# group by
rmse_mp = (forecasts_1M_flaged_2
           .groupby(["horizon", "maturity", "new_MP_in_window"], sort=False)["error"]
           .agg(RMSE_bp=lambda e: np.sqrt(np.mean(e**2)) * 1e4,
                N="size")
           .reset_index())

# --- benchmark ----
forecasts_1M_AFNS = pd.read_csv("forecasts_1M_AFNS.csv", parse_dates=["origin", "target_date"])
forecasts_1M_AFNS_flaged = add_mp_flag(forecasts_1M_AFNS, mp_starts)
forecasts_1M_AFNS_flaged_2 = forecasts_1M_AFNS_flaged[forecasts_1M_AFNS_flaged['origin'].dt.year > 2014]

# group by
rmse_mp_AFNS = (forecasts_1M_AFNS_flaged_2
           .groupby(["horizon", "maturity", "new_MP_in_window"], sort=False)["error"]
           .agg(RMSE_bp=lambda e: np.sqrt(np.mean(e**2)) * 1e4,
                N="size")
           .reset_index())


##########################################
########### TIME SINCE CALBRATION ########
##########################################
#parameter analysis
#read csv file
params_df = pd.read_csv("parameter_estimates.csv", parse_dates=["window_end_date"])
param_cols = [c for c in params_df.columns if c.startswith("param_")]
window_ends = params_df["window_end_idx"].astype(int).tolist()
params_by_end = {
    int(e): row
    for e, row in zip(params_df["window_end_idx"],
                      params_df[param_cols].to_numpy())
}
 ###plotting the kappas
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sns.set_style("whitegrid")
pal = sns.color_palette("Paired")
c_true = pal[5]                    # dark red
c_djta = pal[1]                    # dark blue

df = params_df.sort_values("window_end_date").copy()
df["window_end"] = pd.to_datetime(df["window_end_date"])

kappa_xi = np.exp(df.iloc[:, 2].to_numpy())
kappa_theta = np.exp(df.iloc[:, 4].to_numpy())

sample_end = pd.Timestamp("2026-10-29")          # change to your last date
seg_start = df["window_end"].to_numpy()
seg_end = np.append(seg_start[1:], np.datetime64(sample_end))

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hlines(kappa_xi, seg_start, seg_end, lw=2, color=c_djta, label=r"$\kappa_\xi$")
ax.hlines(kappa_theta, seg_start, seg_end, lw=2, color=c_true, label=r"$\kappa_\theta$")

#for s in seg_start:
#    ax.axvline(s, color="grey", ls="--", lw=0.8, alpha=0.6, zorder=0)

ax.set_xlabel("Date")
ax.set_ylabel(r"$\kappa$")
#ax.set_title("Mean-reversion speeds used in the forecasts (expanding-window re-calibration)")
ax.grid(alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
plt.show()


### time from calibration analysis
dates = pd.DatetimeIndex(pd.to_datetime(t))
refit_dates = dates[window_ends]

fc = forecasts_1M[forecasts_1M["horizon"] == "1M"].copy()
k = refit_dates.searchsorted(fc["origin"], side="right") - 1
fc["months_since_refit"] = ((fc["origin"] - refit_dates[k]).dt.days // 30).clip(0, 11)
rmse_lag = (fc.groupby(["horizon", "maturity", "months_since_refit"])["error"]
            .agg(RMSE_bp=lambda e: np.sqrt(np.mean(e**2)) * 1e4, N="size")
            .reset_index())
scale = fc.groupby(["horizon", "maturity"])["error"].transform(lambda e: np.sqrt(np.mean(e**2)))
fc["error_norm"] = fc["error"] / scale
rel_rmse = (fc.groupby(["horizon", "months_since_refit"])["error_norm"]
            .apply(lambda e: np.sqrt(np.mean(e**2)))
            .rename("relative_RMSE").reset_index())

#we can also to a regression to test weather the slope is significant
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 3, figsize=(12, 3.5), sharey=True)
for ax, m in zip(axes, ["1W", "3M", "6M", "1Y", "2Y", "6Y", "10Y"]):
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

dates = pd.DatetimeIndex(pd.to_datetime(t))
cal_dates = dates[window_ends].to_numpy(dtype="datetime64[ns]")
origin = forecasts_1M["origin"].to_numpy(dtype="datetime64[ns]")
k = np.searchsorted(cal_dates, origin, side="right") - 1
forecasts_1M["cal_window"] = k
forecasts_1M["cal_date"] = cal_dates[k]
forecasts_1M["days_since_cal"] = (forecasts_1M["origin"] - forecasts_1M["cal_date"]).dt.days
forecasts_1M["months_since_cal"] = forecasts_1M["days_since_cal"] // 30   # 0..12 buckets

###########################################################
############ looking at the forecast error for 2022 #######
###########################################################

#we investigate for the lower tenors as these are most affected by interest rate rising
tenors_2022 = ["1M", "3M", "6M", "1Y"]
forecasts_1M_2022 = forecasts_1M[forecasts_1M['maturity'].isin(tenors_2022)]
#forecasts_1M_2022 = forecasts_1M_2022[forecasts_1M_2022["origin"].dt.year == 2022]
forecasts_1M_2022["Year"]= forecasts_1M_2022["origin"].dt.year
# first and second half of 2022
forecasts_1M_2022["Half"] = np.where(forecasts_1M_2022["origin"].dt.month <= 6, "H1", "H2")


rmse_mp_2022 = (forecasts_1M_2022
           .groupby(["horizon", "maturity","Month"], sort=False)["error"]
           .agg(RMSE_bp=lambda e: np.sqrt(np.mean(e**2)) * 1e4,
                N="size")
           .reset_index())

#for the error is y_hat-y so negative means the estimatings was too low
# random walk: forecast = actual yield observed at the origin (looked up before filtering on year)
rw_2022 = (forecasts_1M_2022
           .groupby(["target_date", "maturity"], sort=False)["actual"]
           .first()
           .rename("rw_forecast")
           .reset_index()
           .rename(columns={"target_date": "origin"}))

forecasts_1M_2022 = forecasts_1M_2022.merge(rw_2022, on=["origin", "maturity"], how="left")
forecasts_1M_2022["rw_error"] = forecasts_1M_2022["rw_forecast"] - forecasts_1M_2022["actual"]
forecasts_1M_2022 = forecasts_1M_2022[forecasts_1M_2022["origin"].dt.year == 2022]

rmse_mp_2022 = (forecasts_1M_2022
           .groupby(["horizon", "maturity", "Half"], sort=False)
           .agg(RMSE_bp=("error", lambda e: np.sqrt(np.mean(e**2)) * 1e4),
                RMSE_rw_bp=("rw_error", lambda e: np.sqrt(np.mean(e**2)) * 1e4),
                N=("error", "size"))
           .reset_index())

# --- benchmark ----
forecasts_1M_AFNS = pd.read_csv("forecasts_1M_AFNS.csv", parse_dates=["origin", "target_date"])
#tenors_AFNS_2022 = ["3m", "6m", "9m", "1y"]
tenors_AFNS_2022 = tenors_2022
forecasts_1M_AFNS_2022 = forecasts_1M_AFNS[forecasts_1M_AFNS['maturity'].isin(tenors_AFNS_2022)]
forecasts_1M_AFNS_2022["Year"]= forecasts_1M_AFNS_2022["origin"].dt.year
# first and second half of 2022
forecasts_1M_AFNS_2022["Half"] = np.where(forecasts_1M_AFNS_2022["origin"].dt.month <= 6, "H1", "H2")
forecasts_1M_AFNS_2022 = forecasts_1M_AFNS_2022[forecasts_1M_AFNS_2022["origin"].dt.year == 2022]
rmse_mp_AFNS_2022 = (forecasts_1M_AFNS_2022
           .groupby(["horizon", "maturity", "Half"], sort=False)
           .agg(RMSE_bp=("error", lambda e: np.sqrt(np.mean(e**2)) * 1e4),
                N=("error", "size"))
           .reset_index())
rmse_mp_AFNS_2022_2 = (forecasts_1M_AFNS_2022
           .groupby(["horizon", "maturity", "month"], sort=False)
           .agg(RMSE_bp=("error", lambda e: np.sqrt(np.mean(e**2)) * 1e4),
                N=("error", "size"))
           .reset_index())

######## OLD ###########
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