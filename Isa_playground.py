import numpy as np
from Transition_eq import mu_cal, Lambda_cal, Q_cal, Xbar_P_cal
from Helper_function import load_inputs_csv
import pandas as pd

# -------------------------------------------
# ------- Recreating figur 4 in paper -------
# -------------------------------------------

#used for matlab filtering
def select_tails(Delta_clean, pct_d=5, pct_u=95):
    """MATLAB rule: Δf strictly below the 5th or above the 95th percentile (prctile = 'hazen')."""
    x = Delta_clean["M1"].to_numpy()
    Y_d = np.percentile(x, pct_d, method="hazen")
    Y_u = np.percentile(x, pct_u, method="hazen")
    return Delta_clean[(x < Y_d) | (x > Y_u)].sort_values("date").reset_index(drop=True)



### import data saved by export_sensitivity_inputs (calibration output) ####
folder = 'sensitivity_inputs'
OISZCMP1, BCE_meetings, cal = load_inputs_csv(folder)

# calibrated parameters (already transformed)
params = pd.read_csv(f'{folder}/params.csv', index_col='name')['value']

t = pd.DatetimeIndex(cal['t_y'])
t_J = cal['t_J'].to_numpy()  # jump dates (datetime64)
Z = cal['Z']  # N_mat x N_states x N_obs
d = cal['d']  # N_mat x N_obs
filtered_alpha = cal['State']  # N_states x N_obs, a_{t|t}
N_mat = d.shape[0]
maturities = ['1d', '2d', '1w', '1m', '3m', '6m', '9m', '1y', '2y', '3y',
              '4y', '5y', '6y', '7y', '8y', '9y', '10y'][:N_mat]
ESTRZY = pd.DataFrame(cal['yEster'], index=t, columns=maturities)  # observed yields, decimals

if OISZCMP1 is None:
    OISZCMP1 = pd.read_excel("data.xlsx", sheet_name="OISZCMP1")
else:
    OISZCMP1 = pd.DataFrame({"Date": OISZCMP1.index, "mid": OISZCMP1.to_numpy()})
OISZCMP1["Date"] = pd.to_datetime(OISZCMP1["Date"])

MP_dates_raw = pd.read_csv("data_MP.csv") #maintenance period dates from ECB, with series key and TIME_PERIOD columns

#------Clean data------
# Convert to dates, sort chronologically, remove duplicates
series_key = "MMSR.B.U2._X.BE.S1ZV._Z.T.BO.AT._X.AA._Z._Z.EUR._Z"
MP_series = MP_dates_raw[MP_dates_raw["KEY"] == series_key]
dates = pd.to_datetime(MP_series["TIME_PERIOD"]).drop_duplicates().sort_values()

# Start = previous end + 1 day, End = next TIME_PERIOD value
MP_periods = pd.DataFrame({"Start": dates + pd.Timedelta(days=1),
                           "End": dates.shift(-1)}).dropna().reset_index(drop=True)

#Defining ∆f
#backwards looking
OISMP = OISZCMP1.sort_values("Date").reset_index(drop=True)
Delta_OISMP = pd.DataFrame({
    "date": OISMP["Date"],  # t
    "M1": OISMP["mid"].diff() * 100,  # f_t - f_{t-1}
}).dropna(subset=["M1"]).reset_index(drop=True)


# dates to exclude: each maintenance period start minus 2 business days
exclude_dates_ECB = pd.Series(
    pd.DatetimeIndex(np.concatenate([
        pd.date_range(m - pd.Timedelta(days=1), m + pd.Timedelta(days=6), freq="D").values
        for m in BCE_meetings
    ])).unique().sort_values(),
    name="exclude_date",
)

#backwards looking
Delta_OIS_clean = Delta_OISMP[ ~Delta_OISMP["date"].isin(exclude_dates_ECB)].reset_index(drop=True)
removed = Delta_OISMP[Delta_OISMP["date"].isin(exclude_dates_ECB)]

# threshold: 95th percentile of the absolute changes
Large_moves_matlab = select_tails(Delta_OIS_clean, 5, 95)

### calculate the sensitivity of the model  E_t[∆y | ∆f], beta and residuals ---
h_shift = 1
def sensitivity_fun_matlab(Large_moves, h_shift, t, t_J, ESTRZY, params, Z, d, filtered_alpha):
    """
     yields : DataFrame of observed yield LEVELS (dates x N_mat), same units as the model (decimals).
     Large_moves is in bp, ESTRZY is in decimals, t_J and t are datetime64[D], h_shift is an integer.
     """
    y = ESTRZY.to_numpy(float)
    N_mat = y.shape[1]

    surprises_dates = Large_moves["date"].reset_index(drop=True) # ∆f_t = f_{t+1} - f_t, so the surprise is at t, and the jump is at t+1
    delta_f = Large_moves["M1"].reset_index(drop=True).to_numpy() * 1e-4  # bp -> decimals
    n_surprises = len(surprises_dates)


    #positions of event dates in t
    index1 = pd.Index(t).get_indexer(surprises_dates)
    index2 = index1 + h_shift

    if (index2 >= len(t)).any():
        raise ValueError("t + h runs past the end of the sample")


    #timestep: h, first jumping date: T_1, time to first jumping date: tau_J
    h = pd.Series( (t[index2].values - surprises_dates.values) / np.timedelta64(1, 'D') / 360,
        index=surprises_dates.index,)
    T1 = surprises_dates.apply(lambda t_0: t_J[t_J > t_0].min())
    tau_J = (T1 - surprises_dates) / np.timedelta64(1, 'D') / 360

    # --- calibrated parameters (computed once) ---
    kappa_xi_hat = params['k_xi']
    sigma_xi_hat = params['sig_xi']
    kappa_theta_hat = params['k_theta']
    theta_bar_hat = params['theta_bar']
    sigma_theta_hat = params['sig_theta']
    rho_hat = params['rho']
    lambda_xi_hat = params['lambda_xi']
    lambda_theta_hat = params['lambda_theta']
    a = np.array([1.0, 0.0])

    X_P_hat = Xbar_P_cal(kappa_xi_hat, kappa_theta_hat, rho_hat, sigma_xi_hat, sigma_theta_hat, lambda_xi_hat,
                         lambda_theta_hat, theta_bar_hat)

    #backwards looking
    dy_obs = y[index1] - y[index1-1]

    Beta_DJTA, E_dy, E_dy_df, R_h = (np.full((N_mat, n_surprises), np.nan) for _ in range(4))

    for i in range(len(surprises_dates)):
        Z_t = Z[:, 0:2, index1[i]]
        Z_h = Z[:, 0:2, index2[i]]
        X_t = filtered_alpha[0:2,index1[i]]

        Jumpdate_t = tau_J[i] #T_1-t
        h_size = h[i]
        Q_h = Q_cal(kappa_xi_hat, kappa_theta_hat, rho_hat, sigma_xi_hat, sigma_theta_hat, h_size)
        exp_term_J = Lambda_cal(kappa_xi_hat, kappa_theta_hat, Jumpdate_t-h_size) #exp(-K*(T_1-t-h))
        exp_term_h = Lambda_cal(kappa_xi_hat, kappa_theta_hat, h_size) #exp(-K*h)

        #for all maturities calculate beta
        Cov_t = Z_h @ Q_h @ exp_term_J.T @ a
        var_t = a.T @ exp_term_J @ Q_h @ exp_term_J.T @ a
        Beta_DJTA[:,i] = Cov_t/var_t

        #for all maturitues we calculate E_t^P[∆_hy(t,T)]:
        dA = d[:, index2[i] ] - d[:, index1[i] ]
        E_dy[:, i] = dA + (Z_h - Z_t) @ X_t + Z_h @ (np.identity(2) - exp_term_h) @ (X_P_hat - X_t)

        #for all maturitues we calculate E_t^P[∆_hy(t,T)|∆f_t]
        E_dy_df[:, i] = E_dy[:, i] + Beta_DJTA[:, i] * delta_f[i]

        #now finding the residual: ∆_hy(t,T) - E_t^P[∆_hy(t,T)|∆f_t]
        R_h[:, i] = dy_obs[i,:] - E_dy_df[:, i]
    return dict(dates=surprises_dates, delta_f_bp=delta_f, Beta_DJTA=Beta_DJTA,
                E_dy=E_dy, E_dy_df=E_dy_df, dy_obs=dy_obs.T, R_h=R_h, X_P_hat=X_P_hat)

out_matlab = sensitivity_fun_matlab(Large_moves_matlab, h_shift, t, t_J, ESTRZY, params, Z, d, filtered_alpha)

R_h_bp_matlab = out_matlab["R_h"] * 1e4

## figure 4 plotting ##
import matplotlib.pyplot as plt
PCT = np.nanpercentile(R_h_bp_matlab, [5, 25, 50, 75, 95], axis=1, method="hazen")
print(pd.DataFrame(PCT, index=['p5', 'p25', 'p50', 'p75', 'p95'], columns=maturities).round(2))

x = np.arange(1, N_mat + 1)
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(x, PCT.T, '+:', lw=2)
ax.set_xticks(x, maturities)
ax.set_xlim(1, N_mat)
ax.set_ylim(-11, 11)
ax.set_title('Error percentiles, DJTA (3F)')
ax.legend(['p5', 'p25', 'p50', 'p75', 'p95'], ncol=5)
plt.show()

# -------------------
# --- figure 1 ------
# -------------------
k = 19 # 2022/07/19
k = 71 # 2023/08/31
out_model_bp_matlab = out_matlab["E_dy_df"][:, k] * 1e4          # E_t[Δy | Δf], bp
out_real_bp_matlab  = out_matlab["dy_obs"][:, k] * 1e4           # realized Δy, bp
out_df_bp_matlab    = out_matlab["delta_f_bp"][k] * 1e4          # Δf (stored in decimals) -> bp

x = np.arange(1, len(maturities) + 1)
fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(x, out_model_bp_matlab, '+-', lw=2, label='DJTA')
ax1.plot(x, out_real_bp_matlab, 'o:', lw=2, label='realized')
ax1.axhline(0, color='grey', lw=0.5)
ax1.set_xticks(x, maturities)
ax1.set_xlim(1, len(maturities))
ax1.set_ylim(-1, 40)
ax1.set_ylabel('bp')
ax1.set_title(f"t =2023/08/31;  $\\Delta f_t$ = {out_df_bp_matlab:.2f} bps")
ax1.legend()
plt.show()

# -------------------
# --- figure 2 ------
# -------------------
beta_DJTA_mean_matlab = np.nanmean(out_matlab["Beta_DJTA"], axis=1)  # mean over up AND down moves
beta_down_matlab = np.nanmean(out_matlab["Beta_DJTA"][:, out_matlab["delta_f_bp"] < 0], axis=1)

import statsmodels.api as sm
beta_linreg_matlab = np.full(N_mat, np.nan)
ci_low = np.full(N_mat, np.nan)
ci_high = np.full(N_mat, np.nan)
for j in range(N_mat):
    X = out_matlab["delta_f_bp"].reshape(-1, 1) * 1e4   # Δf as a column vector
    y = out_matlab["dy_obs"][j, :]   * 1e4       # Δy for maturity j in bp
    res = sm.OLS(y, sm.add_constant(X)).fit()
    beta_linreg_matlab[j] = res.params[1];
    ci_low[j] , ci_high[j]  = res.conf_int(0.05)[1]

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(x, beta_DJTA_mean_matlab, '+:', lw=2, label=r'mean($\beta^{DJTA}(t,\tau)$)')
#ax2.plot(x, beta_down_matlab, '+:', lw=2, label=r'mean($\beta^{DJTA}(t,\tau)$) only down')
ax2.plot(x, beta_linreg_matlab, '+:', lw=2, label=r'($\beta(\tau)$)')
ax2.plot(x, ci_low, '+:', lw=2, label=r'($conf low$)')
ax2.plot(x, ci_high, '+:', lw=2, label=r'($conf high$)')
ax2.set_xticks(x, maturities)
ax2.set_xlim(1, len(maturities))
ax2.set_ylim(-0.5, 3.5)
ax2.legend()
plt.show()

end_mine   = pd.to_datetime(Large_moves["end"])          # your moves, end date
end_matlab = pd.to_datetime(Large_moves_matlab["date"])  # MATLAB moves, end date
ecb_meetings = pd.to_datetime(BCE_meetings)

only_mine   = Large_moves[~end_mine.isin(end_matlab)]
only_mine_ecb = only_mine[only_mine["end"].isin(ecb_meetings)]
only_matlab = Large_moves_matlab[~end_matlab.isin(end_mine)]

meet = pd.DatetimeIndex(pd.to_datetime(BCE_meetings)).sort_values()
end_dates = pd.DatetimeIndex(Large_moves.set_index("date").loc[pd.DatetimeIndex(out["dates"]), "end"])
d2m = np.array([ (e - meet)[np.argmin(np.abs((e - meet).days))].days for e in end_dates ])

in_matlab = end_dates.isin(pd.to_datetime(Large_moves_matlab["date"]))
F = out["delta_f_bp"] * 1e4
Y = out["dy_obs"] * 1e4

def beta(mask):
    X1 = np.column_stack([np.ones(mask.sum()), F[mask]])
    return np.linalg.lstsq(X1, Y[:, mask].T, rcond=None)[0][1]

print(pd.DataFrame({
    "MATLAB":           beta(in_matlab),
    "M":      beta(in_matlab | (d2m == 0)),
    "M-1":       beta(in_matlab | (d2m == -1)),
    "M+4-6)":     beta(in_matlab | ((d2m >= 4) & (d2m <= 6))),
    "all":       beta(np.ones(len(F), bool)),
}, index=maturities).round(2))


# --------------------------------------------------------------------------
# ------- Recreating figur 4 in paper but with correct time interval -------
# --------------------------------------------------------------------------

### import data saved by export_sensitivity_inputs (calibration output) ####
folder = 'sensitivity_inputs'
OISZCMP1, BCE_meetings, cal = load_inputs_csv(folder)

# calibrated parameters (already transformed)
params = pd.read_csv(f'{folder}/params.csv', index_col='name')['value']

t = pd.DatetimeIndex(cal['t_y'])
t_J = cal['t_J'].to_numpy()  # jump dates (datetime64)
Z = cal['Z']  # N_mat x N_states x N_obs
d = cal['d']  # N_mat x N_obs
filtered_alpha = cal['State']  # N_states x N_obs, a_{t|t}
N_mat = d.shape[0]
maturities = ['1d', '2d', '1w', '1m', '3m', '6m', '9m', '1y', '2y', '3y',
              '4y', '5y', '6y', '7y', '8y', '9y', '10y'][:N_mat]
ESTRZY = pd.DataFrame(cal['yEster'], index=t, columns=maturities)  # observed yields, decimals

if OISZCMP1 is None:
    OISZCMP1 = pd.read_excel("data.xlsx", sheet_name="OISZCMP1")
else:
    OISZCMP1 = pd.DataFrame({"Date": OISZCMP1.index, "mid": OISZCMP1.to_numpy()})
OISZCMP1["Date"] = pd.to_datetime(OISZCMP1["Date"])

MP_dates_raw = pd.read_csv("data_MP.csv") #maintenance period dates from ECB, with series key and TIME_PERIOD columns

#------Clean data------
# Convert to dates, sort chronologically, remove duplicates
series_key = "MMSR.B.U2._X.BE.S1ZV._Z.T.BO.AT._X.AA._Z._Z.EUR._Z"
MP_series = MP_dates_raw[MP_dates_raw["KEY"] == series_key]
dates = pd.to_datetime(MP_series["TIME_PERIOD"]).drop_duplicates().sort_values()

# Start = previous end + 1 day, End = next TIME_PERIOD value
MP_periods = pd.DataFrame({"Start": dates + pd.Timedelta(days=1),
                           "End": dates.shift(-1)}).dropna().reset_index(drop=True)

#Defining ∆f
#forward looking ------ USED --------
OISMP = OISZCMP1.sort_values("Date").reset_index(drop=True)
Delta_OISMP = pd.DataFrame({
    "date": OISMP["Date"],                                   # t
    "end":  OISMP["Date"].shift(-1),                         # t+1
    "M1":   (OISMP["mid"].shift(-1) - OISMP["mid"]) * 100,   # f_{t+1} - f_t
}).dropna(subset=["M1"]).reset_index(drop=True)

# dates to exclude: each maintenance period start minus 2 business days
exclude_dates_ECB = pd.Series(
    pd.DatetimeIndex(np.concatenate([
        pd.date_range(m - pd.Timedelta(days=1), m + pd.Timedelta(days=6), freq="D").values
        for m in BCE_meetings
    ])).unique().sort_values(),
    name="exclude_date",
)

# keep only rows whose date is NOT one of those forward looking
Delta_OIS_clean = Delta_OISMP[ ~Delta_OISMP["end"].isin(exclude_dates_ECB)].reset_index(drop=True)
removed = Delta_OISMP[Delta_OISMP["end"].isin(exclude_dates_ECB)]

# threshold: 95th percentile of the absolute changes
#threshold = Delta_OIS_clean["M1"].abs().quantile(0.90)
Large_moves_matlab = select_tails(Delta_OIS_clean, 5, 95)

### calculate the sensitivity of the model  E_t[∆y | ∆f], beta and residuals ---
h_shift = 1
def sensitivity_fun(Large_moves, h_shift, t, t_J, ESTRZY, params, Z, d, filtered_alpha):
    """
     yields : DataFrame of observed yield LEVELS (dates x N_mat), same units as the model (decimals).
     Large_moves is in bp, ESTRZY is in decimals, t_J and t are datetime64[D], h_shift is an integer.
     """
    y = ESTRZY.to_numpy(float)
    N_mat = y.shape[1]

    surprises_dates = Large_moves["date"].reset_index(drop=True) # ∆f_t = f_{t+1} - f_t, so the surprise is at t, and the jump is at t+1
    delta_f = Large_moves["M1"].reset_index(drop=True).to_numpy() * 1e-4  # bp -> decimals
    n_surprises = len(surprises_dates)


    #positions of event dates in t
    #forward looking
    index1 = pd.Index(t).get_indexer(surprises_dates)
    index2 = index1 + h_shift

    #timestep: h, first jumping date: T_1, time to first jumping date: tau_J
    h = pd.Series( (t[index2].values - surprises_dates.values) / np.timedelta64(1, 'D') / 360,
        index=surprises_dates.index,)
    T1 = surprises_dates.apply(lambda t_0: t_J[t_J > t_0].min())
    tau_J = (T1 - surprises_dates) / np.timedelta64(1, 'D') / 360

    # --- calibrated parameters (computed once) ---
    kappa_xi_hat = params['k_xi']
    sigma_xi_hat = params['sig_xi']
    kappa_theta_hat = params['k_theta']
    theta_bar_hat = params['theta_bar']
    sigma_theta_hat = params['sig_theta']
    rho_hat = params['rho']
    lambda_xi_hat = params['lambda_xi']
    lambda_theta_hat = params['lambda_theta']
    a = np.array([1.0, 0.0])
    X_P_hat = Xbar_P_cal(kappa_xi_hat, kappa_theta_hat, rho_hat, sigma_xi_hat, sigma_theta_hat, lambda_xi_hat,
                         lambda_theta_hat, theta_bar_hat)

    #observed h-step yield changes y(t+h) - y(t)
    dy_obs = y[index2] - y[index1]

    Beta_DJTA, E_dy, E_dy_df, R_h = (np.full((N_mat, n_surprises), np.nan) for _ in range(4))

    for i in range(len(surprises_dates)):
        Z_t = Z[:, 0:2, index1[i]]
        Z_h = Z[:, 0:2, index2[i]]
        X_t = filtered_alpha[0:2,index1[i]]

        Jumpdate_t = tau_J[i] #T_1-t
        h_size = h[i]
        Q_h = Q_cal(kappa_xi_hat, kappa_theta_hat, rho_hat, sigma_xi_hat, sigma_theta_hat, h_size)
        exp_term_J = Lambda_cal(kappa_xi_hat, kappa_theta_hat, Jumpdate_t-h_size) #exp(-K*(T_1-t-h))
        exp_term_h = Lambda_cal(kappa_xi_hat, kappa_theta_hat, h_size) #exp(-K*h)

        #for all maturities calculate beta
        Cov_t = Z_h @ Q_h @ exp_term_J.T @ a
        var_t = a.T @ exp_term_J @ Q_h @ exp_term_J.T @ a
        Beta_DJTA[:,i] = Cov_t/var_t

        #for all maturitues we calculate E_t^P[∆_hy(t,T)]:
        dA = d[:, index2[i] ] - d[:, index1[i] ]
        E_dy[:, i] = dA + (Z_h - Z_t) @ X_t + Z_h @ (np.identity(2) - exp_term_h) @ (X_P_hat - X_t)

        #for all maturitues we calculate E_t^P[∆_hy(t,T)|∆f_t]
        E_dy_df[:, i] = E_dy[:, i] + Beta_DJTA[:, i] * delta_f[i]

        #now finding the residual: ∆_hy(t,T) - E_t^P[∆_hy(t,T)|∆f_t]
        R_h[:, i] = dy_obs[i,:] - E_dy_df[:, i]
    return dict(dates=surprises_dates, delta_f_bp=delta_f, Beta_DJTA=Beta_DJTA,
                E_dy=E_dy, E_dy_df=E_dy_df, dy_obs=dy_obs.T, R_h=R_h, X_P_hat=X_P_hat)

out = sensitivity_fun(Large_moves_matlab, h_shift, t, t_J, ESTRZY, params, Z, d, filtered_alpha)

Beta_DJTA = out["Beta_DJTA"]
Beta_DJTA_mean = np.nanmean(Beta_DJTA, axis=1)
R_h_bp = out["R_h"] * 1e4
print("X_P_hat:", out["X_P_hat"], "  mean X_t:", filtered_alpha[:2].mean(axis=1))


## figure 4 plotting ##
import matplotlib.pyplot as plt
PCT = np.nanpercentile(R_h_bp, [5, 25, 50, 75, 95], axis=1, method="hazen")
print(pd.DataFrame(PCT, index=['p5', 'p25', 'p50', 'p75', 'p95'], columns=maturities).round(2))

x = np.arange(1, N_mat + 1)
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(x, PCT.T, '+:', lw=2)
ax.set_xticks(x, maturities)
ax.set_xlim(1, N_mat)
ax.set_ylim(-30, 30)
ax.set_title('Error percentiles, DJTA (3F)')
ax.legend(['p5', 'p25', 'p50', 'p75', 'p95'], ncol=5)
plt.show()



#### MERGING ######

h_shift = 1
# Model = "DJTA"  # or "AFNS"
# if Model == "AFNS" the Z = B, d = A

def sensitivity_fun(Large_moves, h_shift, t, t_J, ESTRZY, params, Z, d, filtered_alpha, Model = "DJTA", ModelType = "correlated"):

    if Model == "DJTA":
        kappa_xi_hat = params['k_xi']
        sigma_xi_hat = params['sig_xi']
        kappa_theta_hat = params['k_theta']
        theta_bar_hat = params['theta_bar']
        sigma_theta_hat = params['sig_theta']
        rho_hat = params['rho']
        lambda_xi_hat = params['lambda_xi']
        lambda_theta_hat = params['lambda_theta']
        a = np.array([1.0, 0.0])
        X_P_hat = Xbar_P_cal(kappa_xi_hat, kappa_theta_hat, rho_hat, sigma_xi_hat, sigma_theta_hat, lambda_xi_hat,
                             lambda_theta_hat, theta_bar_hat)
    elif Model == "AFNS":
        lamda_NS, KP_NS, X_P_hat, Sigma_NS, Sigma_xi_NS = unpack_params_AFNS(params, ModelType)
        a = np.array([1.0, 1.0, 0.0])
    else:
        raise ValueError(f"Model must be 'DJTA' or 'AFNS', got {Model!r}")

    y = ESTRZY.to_numpy(float)
    N_mat = y.shape[1]

    surprises_dates = Large_moves["date"].reset_index(drop=True) # ∆f_t = f_{t+1} - f_t, so the surprise is at t, and the jump is at t+1
    delta_f = Large_moves["M1"].reset_index(drop=True).to_numpy() * 1e-4  # bp -> decimals
    n_surprises = len(surprises_dates)

    #positions of event dates in t
    index1 = pd.Index(t).get_indexer(surprises_dates)
    index2 = index1 + h_shift

    #timestep: h, first jumping date: T_1, time to first jumping date: tau_J
    h = pd.Series( (t[index2].values - surprises_dates.values) / np.timedelta64(1, 'D') / 360,
        index=surprises_dates.index,)
    T1 = surprises_dates.apply(lambda t_0: t_J[t_J > t_0].min())
    tau_J = (T1 - surprises_dates) / np.timedelta64(1, 'D') / 360

    #observed h-step yield changes y(t+h) - y(t)
    dy_obs = y[index2] - y[index1]

    Beta, E_dy, E_dy_df, R_h = (np.full((N_mat, n_surprises), np.nan) for _ in range(4))

    for i in range(len(surprises_dates)):
        Jumpdate_t = tau_J[i]
        h_size = h[i]

        if Model == "DJTA":
            Z_t = Z[:, 0:2, index1[i]]
            Z_h = Z[:, 0:2, index2[i]]
            X_t = filtered_alpha[0:2, index1[i]]
            Q_h = Q_cal(kappa_xi_hat, kappa_theta_hat, rho_hat, sigma_xi_hat, sigma_theta_hat, h_size)
            exp_term_J = Lambda_cal(kappa_xi_hat, kappa_theta_hat, Jumpdate_t-h_size) #exp(-K*(T_1-t-h))
            exp_term_h = Lambda_cal(kappa_xi_hat, kappa_theta_hat, h_size) #exp(-K*h)

        elif Model == "AFNS":
            Z_t = Z[:, :, index1[i]]
            Z_h = Z[:, :, index2[i]]
            X_t = filtered_alpha[:, index1[i]]
            exp_term_h, Q_h, mu_NS_h = NS_trans_loadings(KP_NS, Sigma_NS, X_P_hat,
                                                             h_size)  # Lambda_NS = exp(-K*h)
            exp_term_J, Q_J, mu_NS_J = NS_trans_loadings(KP_NS, Sigma_NS, X_P_hat,
                                                             Jumpdate_t - h_size)  # Lambda_NS_J = exp(-K*(T_1-t-h))

        #for all maturities calculate beta
        Cov_t = Z_h @ Q_h @ exp_term_J.T @ a
        var_t = a.T @ exp_term_J @ Q_h @ exp_term_J.T @ a
        Beta[:,i] = Cov_t/var_t

        #for all maturitues we calculate E_t^P[∆_hy(t,T)]:
        dA = d[:, index2[i] ] - d[:, index1[i] ]
        E_dy[:, i] = dA + (Z_h - Z_t) @ X_t + Z_h @ (np.identity(len(a)) - exp_term_h) @ (X_P_hat - X_t)

        #for all maturitues we calculate E_t^P[∆_hy(t,T)|∆f_t]
        E_dy_df[:, i] = E_dy[:, i] + Beta[:, i] * delta_f[i]

        #now finding the residual: ∆_hy(t,T) - E_t^P[∆_hy(t,T)|∆f_t]
        R_h[:, i] = dy_obs[i,:] - E_dy_df[:, i]
    return dict(dates=surprises_dates, delta_f_bp=delta_f, Beta=Beta,
                E_dy=E_dy, E_dy_df=E_dy_df, dy_obs=dy_obs.T, R_h=R_h, X_P_hat=X_P_hat)

out = sensitivity_fun(Large_moves_matlab, h_shift, t, t_J, ESTRZY, param_hat_NS_corr0, B, A, filtered_alpha, Model = "AFNS", ModelType = "correlated")
# -------------------
# --- figure 1 ------
# -------------------
out_dates = out["dates"]
#k = 116 # 2022/07/19
k = 19  # 2023/08/31
out_model_bp = out["E_dy_df"][:, k] * 1e4          # E_t[Δy | Δf], bp
out_real_bp  = out["dy_obs"][:, k] * 1e4           # realized Δy, bp
out_df_bp    = out["delta_f_bp"][k] * 1e4          # Δf (stored in decimals) -> bp

x = np.arange(1, len(maturities) + 1)
fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(x, out_model_bp, '+-', lw=2, label='AFNS')
ax1.plot(x, out_real_bp, 'o:', lw=2, label='realized')
ax1.axhline(0, color='grey', lw=0.5)
ax1.set_xticks(x, maturities)
ax1.set_xlim(1, len(maturities))
#ax1.set_ylim(-1, 35)
ax1.set_ylabel('bp')
ax1.set_title(f"t = 2022/07/19;  $\\Delta f_t$ = {out_df_bp:.2f} bps")
ax1.legend()
plt.show()

# -------------------
# --- figure 2 ------
# -------------------
beta_AFNS_mean = np.nanmean(out["Beta"], axis=1)  # mean over up AND down moves

import statsmodels.api as sm
beta_linreg = np.full(N_mat, np.nan)
ci_low = np.full(N_mat, np.nan)
ci_high = np.full(N_mat, np.nan)
for j in range(N_mat):
    X = out["delta_f_bp"].reshape(-1, 1) * 1e4   # Δf as a column vector
    y = out["dy_obs"][j, :]   * 1e4       # Δy for maturity j in bp
    res = sm.OLS(y, sm.add_constant(X)).fit()
    beta_linreg[j] = res.params[1]
    ci_low[j] , ci_high[j]  = res.conf_int(0.05)[1]


fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(x, beta_AFNS_mean, '+:', lw=2, label=r'mean($\beta^{DJTA}(t,\tau)$)')
ax2.plot(x, beta_linreg, '+:', lw=2, label=r'($\beta(\tau)$)')
ax2.plot(x, ci_low, lw=2, label=r'($conf low$)')
ax2.plot(x, ci_high, lw=2, label=r'($conf high$)')
ax2.set_xticks(x, maturities)
ax2.set_xlim(1, len(maturities))
#ax2.set_ylim(-0.5, 3.5)
ax2.legend()
plt.show()














