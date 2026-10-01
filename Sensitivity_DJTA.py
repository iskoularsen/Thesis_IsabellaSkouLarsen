import numpy as np
from Helper_function import stationary_cov_2f
from Measurement_eq import computeYieldLoadings
from Transition_eq import mu_cal, Lambda_cal, Q_cal, Xbar_P_cal
import time
import pandas as pd

#-----from StateSpaceModel_3F, input we need to calculate beta----
#a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_hat, t, T, t_J)
#loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,
#T = matZC_Estr_cali #get from Calibration file
#t = t_y #get from calibration file
#t_J = t_J.to_numpy() #get from calibration file
#y = yEster_cali.to_numpy() #get from calibration file

#read data
raw_OISZCMP1 = pd.read_excel("data.xlsx", sheet_name="OISZCMP1")
raw_ECB_meetings = pd.read_excel("data.xlsx", sheet_name="BCE_meetings")
ECB_meetings = pd.to_datetime(raw_ECB_meetings.iloc[:, 0])
MP_dates_raw = pd.read_csv("data_MP.csv")

#Clean data.
# Convert to dates, sort chronologically, remove duplicates
series_key = "MMSR.B.U2._X.BE.S1ZV._Z.T.BO.AT._X.AA._Z._Z.EUR._Z"
# Keep only rows for this series
MP_series = MP_dates_raw[MP_dates_raw["KEY"] == series_key]
dates = (
    pd.to_datetime(MP_series["TIME_PERIOD"])
      .drop_duplicates()
      .sort_values()
)

# Start = previous end + 1 day, End = next TIME_PERIOD value
MP_periods = pd.DataFrame({
    "Start": dates + pd.Timedelta(days=1),
    "End":   dates.shift(-1)
})

MP_periods = MP_periods.dropna().reset_index(drop=True)

#Defining ∆f
OISMP = raw_OISZCMP1.sort_values("Date").reset_index(drop=True)

Delta_OISMP = pd.DataFrame({
    "date": OISMP["Date"],                 # t
    "M1":   OISMP["mid"].diff() * 100,     # f_t - f_{t-1}
}).dropna(subset=["M1"]).reset_index(drop=True)

#-----Clean data------
# dates to exclude: each maintenance period start minus 2 business days
exclude_dates = MP_periods["Start"] - pd.offsets.BDay(2)

# keep only rows whose date is NOT one of those
Delta_OIS_clean = Delta_OISMP[
    ~Delta_OISMP["date"].isin(exclude_dates)
].reset_index(drop=True)
removed = Delta_OISMP[Delta_OISMP["date"].isin(exclude_dates)]


# threshold: 95th percentile of the absolute changes
threshold = Delta_OIS_clean["M1"].abs().quantile(0.90)

# keep the 5% largest moves (positive or negative)
Large_moves = Delta_OIS_clean[
    Delta_OIS_clean["M1"].abs() >= threshold
].sort_values("date").reset_index(drop=True)


#------ data needed ------
t_J = t_J.to_numpy() #get from calibration file
t = t_y #get from calibration file

def sensitivity_fun(Large_moves, h_shift, t_J ):
    surprises_dates = Large_moves["date"]
    delta_f = Large_moves["date"]

    index1 = np.flatnonzero(t.isin(surprises_dates))
    index2 = index1 + h_shift

    #timestep
    h = pd.Series(
        (t.iloc[index2].values - surprises_dates.values) / np.timedelta64(1, 'D') / 360,
        index=surprises_dates.index,
    )

    #first jumping date
    T1 = surprises_dates.apply(lambda t_0: t_J[t_J > t_0].min())
    tau_J = (T1 - surprises_dates) / np.timedelta64(1, 'D') / 360

    #---we need loading matricies using kalibrated values---
    #a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_hat, t, T, t_J) ---- Z from here
    #Q = Q_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, h) --- v(h)
    kappa_xi_hat = np.exp(param_hat[0])
    sigma_xi_hat = np.exp(param_hat[1])
    kappa_theta_hat = np.exp(param_hat[2])
    theta_bar_hat = param_hat[3]
    sigma_theta_hat= np.exp(param_hat[4])
    omega = np.exp(param_hat[5])  # jumping process
    a = np.array([1, 0])  # fixed jumping process
    rho_hat = 0.9 * (1 - 2 * np.exp(param_hat[6]) / (1 + np.exp(param_hat[6])))
    sigma = np.exp(param_hat[7])
    #Lambda = Lambda_cal(kappa_xi, kappa_theta, dt[i]) --- exp(-Kdt)

    #to calculate
    # X_t = first two elements of alpha though the kalman filter: filtered_alpha


    Beta_DJTA = np.full((N_mat, len(surprises_dates)), np.nan)

    for i in range(len(surprises_dates)):
        Jumpdate_t = tau_J[i]
        h_size = h[i]
        Z_h = Z[:,0:2, index2[i] ]
        X_t = filtered_alpha[:,index1[i]]
        X_Q = np.array([theta_bar_hat, theta_bar_hat])
        V_h = Q_cal(kappa_xi_hat, kappa_theta_hat, rho_hat, sigma_xi_hat, sigma_theta_hat, h_size)
        exp_term = Lambda_cal(kappa_xi_hat, kappa_theta_hat, Jumpdate_t-h_size)

        #for all maturities calculate beta
        Cov_t = Z_h @ V_h @ exp_term @ a
        var_t = a.T @ exp_term @ V_h @ exp_term.T @ a
        Beta_DJTA[:,i] = Cov_t/var_t

        #for all maturitues we calculate E_t^Q[∆_hy(t,T)]:
        dA = d[:, index2[i] ] - d[:, index1[i] ]
        dZ =  Z[:,0:2, index2[i] ] - Z[:,0:2, index1[i] ]
        exp_term_h = Lambda_cal(kappa_xi_hat, kappa_theta_hat, h_size)
        E_dy = dA + dZ @ X_t + Z_h * (np.identity(2)-exp_term_h)@(X_Q-X_t)


    Beta_DJTA_mean = Beta_DJTA.mean(axis=1)

#more directly from the MATHLAB implementation
pct_d, pct_u = 5, 95
Y_d = np.percentile(Delta_OISMP["M1"], pct_d, method="hazen")
Y_u = np.percentile(Delta_OISMP["M1"], pct_u, method="hazen")

DJ_d = Delta_OISMP.loc[Delta_OISMP["M1"] < Y_d, ["date", "M1"]].rename(columns={"M1": "F1"}).reset_index(drop=True)
DJ_u = Delta_OISMP.loc[Delta_OISMP["M1"] > Y_u, ["date", "M1"]].rename(columns={"M1": "F1"}).reset_index(drop=True)
N_d, N_u = len(DJ_d), len(DJ_u)

PCT_MP = np.percentile(
    np.concatenate([DJ_d["F1"].to_numpy(), DJ_u["F1"].to_numpy()]),
    [5, 25, 50, 75, 95],
    method="hazen",
)

###### tying to calculate beta fran DJTA #####
raw_OISZC = pd.read_excel("data.xlsx", sheet_name="OISZC")
t = raw_OISZC['Date']
h = np.diff(raw_OISZC['Date'])/ np.timedelta64(1, 'D') /360




