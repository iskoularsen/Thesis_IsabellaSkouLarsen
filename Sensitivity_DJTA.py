import numpy as np
from Helper_function import stationary_cov_2f
from Measurement_eq import computeYieldLoadings
from Transition_eq import mu_cal, Lambda_cal, Q_cal, Xbar_P_cal
from Helper_function import load_inputs_csv
import time
import pandas as pd

#-----from StateSpaceModel_3F, input we need to calculate beta----
#a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_hat, t, T, t_J)
#loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,
#T = matZC_Estr_cali #get from Calibration file
#t = t_y #get from calibration file
#t_J = t_J.to_numpy() #get from calibration file
#y = yEster_cali.to_numpy() #get from calibration file
#raw_OISZCMP1 = pd.read_excel("data.xlsx", sheet_name="OISZCMP1")
#raw_ECB_meetings = pd.read_excel("data.xlsx", sheet_name="BCE_meetings")
#raw_ECB_meetings = pd.to_datetime(raw_ECB_meetings.iloc[:, 0])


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
exclude_dates = MP_periods["Start"] - pd.offsets.BDay(2)

# keep only rows whose date is NOT one of those forward looking
Delta_OIS_clean = Delta_OISMP[ ~Delta_OISMP["end"].isin(exclude_dates)].reset_index(drop=True)
removed = Delta_OISMP[Delta_OISMP["end"].isin(exclude_dates)]

# threshold: 95th percentile of the absolute changes
threshold = Delta_OIS_clean["M1"].abs().quantile(0.90)

# keep the 5% largest moves (positive or negative)
Large_moves = Delta_OIS_clean[ Delta_OIS_clean["M1"].abs() >= threshold].sort_values("date").reset_index(drop=True)

### calculate the sensitivity of the model  E_t[∆y | ∆f], beta and residuals ---
h_shift = 1
def sensitivity_fun(Large_moves, h_shift, t, t_J, ESTRZY, params, Z, d, filtered_alpha):
    y = ESTRZY.to_numpy(float)
    N_mat = y.shape[1]

    surprises_dates = Large_moves["date"].reset_index(drop=True) # ∆f_t = f_{t+1} - f_t, so the surprise is at t, and the jump is at t+1
    delta_f = Large_moves["M1"].reset_index(drop=True).to_numpy() * 1e-4  # bp -> decimals
    n_surprises = len(surprises_dates)

    #positions of event dates in t
    index1 = pd.Index(t).get_indexer(surprises_dates)
    index2 = index1 + h_shift

    #timestep: h, first jumping date: T_1, time to first jumping date: tau_J
    h = pd.Series( (t[index2].values - surprises_dates.values) / np.timedelta64(1, 'D') / 365,
        index=surprises_dates.index,)
    T1 = surprises_dates.apply(lambda t_0: t_J[t_J > t_0].min())
    tau_J = (T1 - surprises_dates) / np.timedelta64(1, 'D') / 365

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

        Jumpdate_t = tau_J[i]
        h_size = h[i]
        Q_h = Q_cal(kappa_xi_hat, kappa_theta_hat, rho_hat, sigma_xi_hat, sigma_theta_hat, h_size)
        exp_term_J = Lambda_cal(kappa_xi_hat, kappa_theta_hat, Jumpdate_t-h_size) #exp(-K*(T_1-t-h))
        exp_term_h = Lambda_cal(kappa_xi_hat, kappa_theta_hat, h_size) #exp(-K*h)

        #for all maturities calculate beta
        Cov_t = Z_h @ Q_h @ exp_term_J.T @ a
        var_t = a.T @ exp_term_J @ Q_h @ exp_term_J.T @ a
        Beta_DJTA[:,i] = Cov_t/var_t

        #for all maturitues we calculate E_t^P[∆_hy(t,T)]:
        is_jump = np.isin(t[index1], t_J) #new
        dA = d[:, index2[i] ] - d[:, index1[i] ]
        E_dy[:, i] = dA + (Z_h - Z_t) @ X_t + Z_h @ (np.identity(2) - exp_term_h) @ (X_P_hat - X_t) + is_jump[i] * Z[:, 2, index2[i]] * X_t[0] #new check that it has a value whenever there is a jump

        #for all maturitues we calculate E_t^P[∆_hy(t,T)|∆f_t]
        E_dy_df[:, i] = E_dy[:, i] + Beta_DJTA[:, i] * delta_f[i]

        #now finding the residual: ∆_hy(t,T) - E_t^P[∆_hy(t,T)|∆f_t]
        R_h[:, i] = dy_obs[i,:] - E_dy_df[:, i]
    return dict(dates=surprises_dates, delta_f_bp=delta_f, Beta_DJTA=Beta_DJTA,
                E_dy=E_dy, E_dy_df=E_dy_df, dy_obs=dy_obs.T, R_h=R_h, X_P_hat=X_P_hat)

out = sensitivity_fun(Large_moves, h_shift, t, t_J, ESTRZY, params, Z, d, filtered_alpha)

# -------------------
# --- figure 4 ------
# -------------------
import matplotlib.pyplot as plt
R_h_bp = out["R_h"] * 1e4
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


# -------------------
# --- figure 1 ------
# -------------------
out_dates = out["dates"]
#k = 25 # 2022/07/19
k = 90  # 2023/08/31
out_model_bp = out["E_dy_df"][:, k] * 1e4          # E_t[Δy | Δf], bp
out_real_bp  = out["dy_obs"][:, k] * 1e4           # realized Δy, bp
out_df_bp    = out["delta_f_bp"][k] * 1e4          # Δf (stored in decimals) -> bp

x = np.arange(1, len(maturities) + 1)
fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(x, out_model_bp, '+-', lw=2, label='DJTA')
ax1.plot(x, out_real_bp, 'o:', lw=2, label='realized')
ax1.axhline(0, color='grey', lw=0.5)
ax1.set_xticks(x, maturities)
ax1.set_xlim(1, len(maturities))
ax1.set_ylim(1, -35)
ax1.set_ylabel('bp')
ax1.set_title(f"t = 2023/08/31;  $\\Delta f_t$ = {out_df_bp:.2f} bps")
ax1.legend()
plt.show()

# -------------------
# --- figure 2 ------
# -------------------
beta_DJTA_mean = np.nanmean(out["Beta_DJTA"], axis=1)  # mean over up AND down moves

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
ax2.plot(x, beta_DJTA_mean, '+:', lw=2, label=r'mean($\beta^{DJTA}(t,\tau)$)')
ax2.plot(x, beta_linreg, '+:', lw=2, label=r'($\beta(\tau)$)')
ax2.plot(x, ci_low, lw=2, label=r'($conf low$)')
ax2.plot(x, ci_high, lw=2, label=r'($conf high$)')
ax2.set_xticks(x, maturities)
ax2.set_xlim(1, len(maturities))
ax2.set_ylim(-0.5, 3.5)
ax2.legend()
plt.show()

# --------------- data remove ECB meeting dates ---------------
# -------------------------------------------------------------

# 1) roll day: two business days before each new maintenance period
exclude_roll = pd.DatetimeIndex(MP_periods["Start"] - pd.offsets.BDay(2))
# 2) ECB meeting days
exclude_ecb = pd.DatetimeIndex(pd.to_datetime(BCE_meetings))
# combined, normalized to midnight, unique and sorted
exclude_dates_roll_ecb = exclude_roll.append(exclude_ecb).normalize().unique().sort_values()

# keep only rows whose date is NOT one of those forward looking
Delta_OIS_clean_roll_ecb = Delta_OISMP[ ~Delta_OISMP["end"].isin(exclude_dates_roll_ecb)].reset_index(drop=True)
removed_roll_ecb = Delta_OISMP[Delta_OISMP["end"].isin(exclude_dates_roll_ecb)]
threshold_roll_ecb = Delta_OIS_clean_roll_ecb["M1"].abs().quantile(0.90)
Large_moves_roll_ecb = Delta_OIS_clean_roll_ecb[ Delta_OIS_clean_roll_ecb["M1"].abs() >= threshold_roll_ecb].sort_values("date").reset_index(drop=True)
out_roll_ecb = sensitivity_fun(Large_moves_roll_ecb, h_shift, t, t_J, ESTRZY, params, Z, d, filtered_alpha)

# -------------------
# --- figure 2 ------
# -------------------
beta_DJTA_mean_roll_ecb = np.nanmean(out_roll_ecb["Beta_DJTA"], axis=1)  # mean over up AND down moves

import statsmodels.api as sm
beta_linreg_roll_ecb = np.full(N_mat, np.nan)
ci_low_roll_ecb = np.full(N_mat, np.nan)
ci_high_roll_ecb = np.full(N_mat, np.nan)
for j in range(N_mat):
    X = out_roll_ecb["delta_f_bp"].reshape(-1, 1) * 1e4   # Δf as a column vector
    y = out_roll_ecb["dy_obs"][j, :]   * 1e4       # Δy for maturity j in bp
    res = sm.OLS(y, sm.add_constant(X)).fit()
    beta_linreg_roll_ecb[j] = res.params[1]
    ci_low_roll_ecb[j] , ci_high_roll_ecb[j]  = res.conf_int(0.05)[1]


fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(x, beta_DJTA_mean_roll_ecb, '+:', lw=2, label=r'mean($\beta^{DJTA}(t,\tau)$)')
ax2.plot(x, beta_linreg_roll_ecb, '+:', lw=2, label=r'($\beta(\tau)$)')
ax2.plot(x, ci_low_roll_ecb, lw=2, label=r'($conf low$)')
ax2.plot(x, ci_high_roll_ecb, lw=2, label=r'($conf high$)')
ax2.set_xticks(x, maturities)
ax2.set_xlim(1, len(maturities))
ax2.set_ylim(-0.5, 3.5)
ax2.legend()
plt.show()

# -------------------
# --- figure 4 ------
# -------------------
import matplotlib.pyplot as plt
R_h_bp_roll_ecb = out_roll_ecb["R_h"] * 1e4
PCT_roll_ecb  = np.nanpercentile(R_h_bp_roll_ecb, [5, 25, 50, 75, 95], axis=1, method="hazen")
print(pd.DataFrame(PCT_roll_ecb , index=['p5', 'p25', 'p50', 'p75', 'p95'], columns=maturities).round(2))

x = np.arange(1, N_mat + 1)
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(x, PCT_roll_ecb .T, '+:', lw=2)
ax.set_xticks(x, maturities)
ax.set_xlim(1, N_mat)
ax.set_ylim(-30, 30)
ax.set_title('Error percentiles, DJTA (3F)')
ax.legend(['p5', 'p25', 'p50', 'p75', 'p95'], ncol=5)
plt.show()
