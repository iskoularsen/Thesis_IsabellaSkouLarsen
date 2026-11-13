import numpy as np
from Helper_function import stationary_cov_2f
from Measurement_eq import computeYieldLoadings
from Transition_eq import mu_cal, Lambda_cal, Q_cal, Xbar_P_cal
import time
import pandas as pd



###### USER INPUT #######
#param: unconstrained parameters to be estimated (we transform the constrained parameters using exp)
#        k_xi = exp(param(1));
#        sig_xi = exp(param(2));
#        k_theta = exp(param(3));
#        theta_bar = param(4);
#        sig_theta = exp(param(5));
#        w_J = exp(param(6));% w_J % std dev of jumps
#        rho = 1 - 2*exp(param(7))/(1+exp(param(7)));% correlation between xi and theta
#        sigma = exp(param(8));  % std dev measurement error
#        lambda_xi = param(9); % market price of risk of xi
#        lambda_theta = param(10); % market price of risk of theta
#        gamma = exp(param(11)); % change of measure fo jumps ?????

#t: observation time points n_obs x 1
#T: matrix of maturity time points for the ESTR ZCB n_obs x n_maturity
#t_J: possible jump dates (actual and extrapolated) n_jumps x 1
#########################

####### State Space #######
#--Measurement Equation--
# y_i = d_i + Z_i \alpha_i + Sigma_i \epsilon_i, for i=1,...n_obs, y is N_estr x 1

#--Transition Equation--
# \alpha_{i+1} = b_i + M_i \alpha_i + Omega_i \epsilon_i
##########################

# setting start values
param= np.array([0.4083, -5.4323, 0.3059, 0.2,  -5.7018, -6.1787,  10.8253, -7.5671, 0, 0])
#T = matZC_Estr_cali #get from Calibration file
#t = t_y #get from calibration file
#t_J = t_J.to_numpy() #get from calibration file
T = matZC_Estr_cali_np
t = t_y_np
t_J = t_J_np

def StateSpaceModel_3f(param, t, T, t_J):
    N_obs =  T.shape[0] #number of observations
    N_mat = T.shape[1] #number of maturities
    N_states = 3 #Number of latent states

    #initializing the loadings
    #measurement matrices
    d = np.full((N_mat, N_obs), np.nan)
    Z = np.full((N_mat, N_states, N_obs), np.nan)
    Sigma = np.full((N_mat, N_mat + 3, N_obs), np.nan) #this is same across all i could be defined as a matrix in 2D

    #transition matrices
    b = np.full((N_states, N_obs), np.nan)
    M = np.full((N_states,N_states,N_obs), np.nan)
    Omega = np.full((N_states,N_states,N_obs), np.nan)

    #Correct parameters
    kappa_xi = np.exp(param[0])
    sigma_xi = np.exp(param[1])
    kappa_theta = np.exp(param[2])
    theta_bar = param[3] * 1e-3
    sigma_theta = np.exp(param[4])
    omega = np.exp(param[5]) #jumping process
    #a = np.array([1, 0])  # fixed jumping process
    a = (1.0, 0.0)
    #rho = 0.9*(1-2*np.exp(param[6])/(1+np.exp(param[6])))
    rho = 0.9* (1 - 2 * np.exp(param[6]) / (1 + np.exp(param[6])))
    sigma = np.exp(param[7]) #std measurement error

    if len(param) == 8:
        lambda_xi = 0  # market price of risk of xi
        lambda_theta = 0  # market price of risk of theta
    else:
        lambda_xi = param[8]  # market price of risk of xi
        lambda_theta = param[9]  # market price of risk of theta

    ACT365 = 365
    indicator = np.isin(t, t_J).astype(int)
    dt = np.diff(t) / np.timedelta64(1, 'D') / ACT365
    dt = np.append(dt, dt[-1])

    #Constant entries for Measurement matrix
    Sigma[:,:N_mat,:]= sigma*np.identity(N_mat)[:, :, None]
    Sigma[:, N_mat:N_mat+3, :] = 0

    #constant entries for transition matrix
    M[2, 1, :] = 0
    M[0:2, 2, :] = 0
    M[2, 2, :] = 1
    M[2, 0, :] = indicator
    b[2, :] = 0
    Omega[2, 0:2, :] = 0
    Omega[0:2, 2, :] = 0
    Omega[2, 2, :] = omega * indicator

    # plain Python floats are much faster than numpy scalars in the loop
    kappa_xi, sigma_xi, kappa_theta, theta_bar = float(kappa_xi), float(sigma_xi), float(kappa_theta), float(theta_bar)
    sigma_theta, omega, rho, sigma = float(sigma_theta), float(omega), float(rho), float(sigma)

    #check for i=21 and j=3 that the first entery in t_J is a jumping point
    for i in range(N_obs): #start: i=0 end:i=1560
        for j in range(N_mat): #start: j=0 end j:16
            #A, z = computeYieldLoadings(t[i], T.iloc[i,j], t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar)
            A, z = computeYieldLoadings(t[i], T[i, j], t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar)
            Z[j,:,i] = np.append(z, 1)
            d[j,i] = A
        mu = mu_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, theta_bar, dt[i])
        Lambda = Lambda_cal(kappa_xi, kappa_theta, dt[i])
        Q = Q_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, dt[i])
        h = np.linalg.cholesky(Q)
        M[0:2,0:2,i] = Lambda
        b[0:2,i] = mu
        Omega[0:2,0:2,i] = h

    #initial distributions
    Xbar_P = Xbar_P_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, theta_bar)
    a_int = np.append(Xbar_P, 0)
    S = stationary_cov_2f(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta)
    P_int = np.zeros((3, 3))
    P_int[:2, :2] = S
    P_int[2, 2] = omega ** 2

    return a_int, P_int, d, Z, Sigma, b, M , Omega
start = time.time()
a_int, P_int, d, Z, Sigma, b, M , Omega = StateSpaceModel_3f(param, t, T, t_J)
end = time.time()
print(end-start)

y = yEster_cali.to_numpy()
def kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int, P_int):
    N_obs, N_mat = y.shape
    N_states = M.shape[0]

    alpha = a_int.copy()
    P = P_int.copy()
    loglik = 0.0

    filtered_alpha = np.full((N_states, N_obs), np.nan)
    filtered_P = np.full((N_states, N_states, N_obs), np.nan)
    innovations = np.full((N_mat, N_obs), np.nan)
    innov_cov = np.full((N_mat, N_mat, N_obs), np.nan)

    for i in range(N_obs):
        Zi, di = Z[:, :, i], d[:, i]
        Ri = Sigma[:, :, i] @ Sigma[:, :, i].T

        # ---- UPDATE ----
        v = y[i, :] - di - Zi @ alpha
        F = Zi @ P @ Zi.T + Ri
        F_inv = np.linalg.inv(F)

        K = P @ Zi.T @ F_inv
        alpha_upd = alpha + K @ v
        P_upd = P - K @ Zi @ P

        filtered_alpha[:, i] = alpha_upd
        filtered_P[:, :, i] = P_upd
        innovations[:, i] = v
        innov_cov[:, :, i] = F

        sign, logdet = np.linalg.slogdet(F)
        loglik += -0.5 * (logdet + v @ F_inv @ v)

        # ---- PREDICT (for next day) ----
        Mi, bi = M[:, :, i], b[:, i]
        Qi = Omega[:, :, i] @ Omega[:, :, i].T
        alpha = Mi @ alpha_upd + bi
        P = Mi @ P_upd @ Mi.T + Qi
    return loglik, filtered_alpha, filtered_P, innovations, innov_cov

from scipy.optimize import minimize

def neg_loglik(param, t, T, t_J, y):
    try:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param, t, T, t_J)
            loglik, *_ = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int, P_int)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError, OverflowError):
        return 1e10
    if not np.isfinite(loglik):
        return 1e10
    return -loglik

# start values (note: theta_bar is now 0.2 instead of 0.0002 because of the 1e-3 scaling)
param = np.array([0.4083, -5.4323, 0.3059, 0.2, -5.7018, -6.1787, 10.8253, -7.5671, 0, 0])

# prints progress after each iteration so you can see it is working
iteration = [0]
def show_progress(x):
    iteration[0] += 1
    print(f"iteration {iteration[0]}: -loglik = {neg_loglik(x, t_period1, T_period1, t_J, y_period1):.4f}")

#####################################################
#################### CALIBRATION ####################
#####################################################

start = time.time()
result = minimize(neg_loglik,param_hat_whole, args=(t, T, t_J, y), method='L-BFGS-B', callback=show_progress, options={'maxiter': 500})
end = time.time()

print(f"time: {(end - start) / 60:.1f} min")
print(result.message)
print("estimated param:", result.x)
param_hat_whole = result.x
natural_pam_whole  = to_natural(param_hat_whole)
param_hat_whole = np.array([ 3.95101376e-01, -5.74406434e+00, -7.13305639e-01,  4.40592678e-01,
       -6.11833760e+00, -6.36050572e+00,  1.08249816e+01, -7.48559381e+00,
        8.95115284e-03, -2.76314268e-03])


#now we have the callibrated estimates, now we want to plot the term structures:
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_hat_whole, t, T, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,P_int)

export_sensitivity_inputs( result.x, t, t_J, yEster_cali, d, Z, filtered_alpha,
                              out_dir='sensitivity_inputs',
                              OISZCMP1=raw_OISZCMP1,          # optional: Series/DataFrame of the OIS over next MP
                              BCE_meetings=raw_ECB_meetings)  # optional: ECB meeting dates

# --Filtered fit: y_hat_{t|t} = d_t + Z_t a_{t|t}  (info up to and including t)--
#y = yEster_cali.to_numpy() #from calibration
N_obs, N_mat = y.shape
yfit_tt = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_tt[i, :] = d[:, i] + Z[:, :, i] @ filtered_alpha[:, i]
rmse_whole = np.sqrt(np.nanmean((y - yfit_tt) ** 2, axis=0)) * 1e4

#--One-step-ahead fit: y_hat_{t|t-1} = d_t + Z_t a_{t|t-1}  (info up to t-1)--
#innovations are v_t = y_t - d_t - Z_t a_{t|t-1}, so the prediction is y_t - v_t
yfit_tt1 = y - innovations.T

################ subperiod analysis ###################
#first period is from the begining to 02-10-2020
dates = pd.DatetimeIndex(pd.to_datetime(t))
index1 = dates.searchsorted("2020-10-03")
T_period1 = T[0:index1,]
t_period1 = t[0:index1]
y_period1 = y[0:index1,]

start = time.time()
result_period1_restr = minimize(neg_loglik,param_period2, args=(t_period1, T_period1, t_J, y_period1), method='L-BFGS-B', callback=show_progress, options={'maxiter': 500})
end = time.time()
print(f"time: {(end - start) / 60:.1f} min")
print(result_period1.message)
print("estimated param:", result_period1_unrestr.x)
param_period1_restr = result_period1_restr.x
natural_pam_p1 = to_natural(param_period1)
#### this is not correct and needs to be calculated again #####
param_period1_restr = np.array([-4.38157329e+00, -6.31808990e+00, -4.23042453e-01,  4.53077522e-01,
       -5.75236848e+00, -6.16403399e+00,  1.08203127e+01, -7.53135144e+00,
       -4.47489354e-03, -1.69029142e-01])
param_period1_unrestr = np.array([-0.99135336, -6.26668384,  0.07538037,  0.58040466, -5.51796227,
       -6.1520615 , 10.8243143 , -7.5443435 ,  0.06876626, -0.03216897])
param_period1 = np.array([-9.91490118e-01, -6.26666073e+00,  7.54975177e-02,  5.80441962e-01,
       -5.51789823e+00, -6.15353038e+00,  1.08222220e+01, -7.54432722e+00,
       -4.80317223e-03, -4.42237120e-02])
#fitting values to get rsme
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_period1_unrestr, t_period1, T_period1, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y_period1, d, Z, Sigma, b, M, Omega, a_int,P_int)
N_obs, N_mat = y_period1.shape
yfit_period1 = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_period1[i, :] = d[:, i] + Z[:, :, i] @ filtered_alpha[:, i]
rmse_period1_unrestr = np.sqrt(np.nanmean((y_period1 - yfit_period1) ** 2, axis=0)) * 1e4

#second period is from 03-10-2020 and thereafter
T_period2 = T[index1:,]
t_period2 = t[index1:]
y_period2 = y[index1:,]
start = time.time()
result_period2 = minimize(neg_loglik,param_hat_whole, args=(t_period2, T_period2, t_J, y_period2), method='L-BFGS-B', callback=show_progress, options={'maxiter': 500})
end = time.time()
print(f"time: {(end - start) / 60:.1f} min")
print(result_period2.message)
print("estimated param:", result_period2.x)
param_period2 = result_period2.x
natural_pam_p2 = to_natural(param_period2)
param_period2= np.array([ 3.33181423e-01, -5.60983917e+00,  3.08055740e-01,  1.97729313e-01,
       -5.85408740e+00, -6.85021571e+00,  1.08251439e+01, -7.79659023e+00,
        5.97176572e-02, -2.41018702e-03])
#fitting values to get rsme
a_int_2, P_int_2, d_2, Z_2, Sigma_2, b_2, M_2, Omega_2 = StateSpaceModel_3f(param_period2, t_period2, T_period2, t_J)
loglik_2, filtered_alpha_2, filtered_P_2, innovations_2, innov_cov_2 = kalman_filter_loglik(y_period2, d_2, Z_2, Sigma_2, b_2, M_2, Omega_2, a_int_2,P_int_2)
N_obs, N_mat = y_period2.shape
yfit_period2 = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_period2[i, :] = d_2[:, i] + Z_2[:, :, i] @ filtered_alpha_2[:, i]
rmse_period2 = np.sqrt(np.nanmean((y_period2 - yfit_period2) ** 2, axis=0)) * 1e4

####### Columns of y for the target maturities #######
col_idx = [8, 9, 10, 11]   # 1M, 1Y, 3Y, 10Y in the order of ESTRZY
labels = ['ON', 'TN', '1W', '1M']
print("Columns used:", [yEster_cali.columns[j] for j in col_idx])
print("Tenor (years, ACT/360) on first date:", np.round(tenor_years.iloc[0,0:4], 3))

########## PLOTS ############
# ---- plotting the fittet values y againt the observed y -----
import matplotlib.dates as mdates
import seaborn as sns

sns.set_style("darkgrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())
col_idx = [0, 16]      # ON, 10Y
labels = ["ON", "10Y"]
fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
for ax, j, lab in zip(axes, col_idx, labels):
    ax.plot(dates, y[:, j], color=colors[3], linewidth=1, label=r"$y_t$")
    ax.plot(dates, yfit_tt[:, j], color=colors[0], linewidth=1, label=r"$\hat{y}_{t|t}$")
    ax.text(0.01, 0.92, lab, transform=ax.transAxes,
            fontsize=13, va="top", ha="left")

axes[0].legend(loc="upper right", fontsize=12, frameon=False)
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.subplots_adjust(hspace=0.08)
plt.show()

# ---- plotting the filtered state across time ----
sns.set_style("darkgrid")
colors = sns.color_palette()
dates = t.ravel()
fig, ax = plt.subplots(figsize=(14, 3.5))
ax.plot(dates, filtered_alpha[0, :], color=colors[0], linewidth=1)
ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
ax.text(0.01, 0.92, r"$r_t$", transform=ax.transAxes,fontsize=14, va="top", ha="left")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.show()

#together
sns.set_style("darkgrid")
colors = sns.color_palette()
dates = t.ravel()

fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
axes[0].plot(dates,  filtered_alpha[0, :], color=colors[0], linewidth=1, label=r"$\xi_t$")
axes[0].plot(dates, filtered_alpha[1, :], color=colors[3], linewidth=1, label=r"$\theta_t$")
axes[0].legend(loc="upper left", fontsize=12, frameon=False)
axes[1].plot(dates, filtered_alpha[2, :], color=colors[0], linewidth=1)
axes[1].text(0.01, 0.92, r"$r_t$", transform=axes[1].transAxes,fontsize=13, va="top", ha="left")
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.subplots_adjust(hspace=0.08)
plt.show()

##----subperiod---
dates = t_period2.ravel()
fig, ax = plt.subplots(figsize=(14, 3.5))
ax.plot(dates, filtered_alpha_2[2, :], linewidth=1)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_title("Filtered state 1")
plt.show()


#####################################################
################## IN-OUT OF SAMPLE #################
#####################################################
#using up to 2024 of the data we calibrate the model
dates = pd.DatetimeIndex(pd.to_datetime(t))
index_IO = dates.searchsorted("2024-01-01")
T_period_IO = T[0:index_IO,]
t_period_IO = t[0:index_IO]
y_period_IO = y[0:index_IO,]
start = time.time()
result_period_IO = minimize(neg_loglik,param_hat_whole, args=(t_period_IO, T_period_IO, t_J, y_period_IO), method='L-BFGS-B', callback=show_progress, options={'maxiter': 500})
end = time.time()
print(f"time: {(end - start) / 60:.1f} min")
print(result_period_IO.message)
print("estimated param:", result_period_IO.x)
param_periodIQ = result_period_IO.x
param_periodIQ = np.array([ 2.90348798e-01, -5.82123265e+00, -6.24157434e-01,  4.78811937e-01,
       -5.99270611e+00, -6.35153288e+00,  1.08250234e+01, -7.46661947e+00,
        1.05274227e-02, -3.39619535e-03])

#not using this we fit the whole period
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_periodIQ, t, T, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,P_int)
N_obs, N_mat = y.shape
yfit_IO = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_IO[i, :] = d[:, i] + Z[:, :, i] @ filtered_alpha[:, i]
rmse_IN = np.sqrt(np.nanmean((y[0:index_IO,] - yfit_IO[0:index_IO,]) ** 2, axis=0)) * 1e4
rmse_OUT = np.sqrt(np.nanmean((y[index_IO:,] - yfit_IO[index_IO:,]) ** 2, axis=0)) * 1e4

#plotting RMSE across time
rmse_IO = np.sqrt(np.nanmean((y - yfit_IO) ** 2, axis=1)) * 1e4

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
sns.set_style("darkgrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())

fig, ax = plt.subplots(figsize=(14, 2.5))
for rmse, c, lab in [(rmse_IO, colors[0], "Model"), (rmse_IO_AFNS, colors[3], "Benchmark")]:
    ax.plot(dates[3511:index_IO], rmse[3511:index_IO], color=c, linewidth=1, label=lab)
    ax.plot(dates[index_IO - 1:], rmse[index_IO - 1:], color=c, linewidth=1, alpha=0.4)

ax.axvline(dates[index_IO], color="grey", linestyle="--", linewidth=0.8)
ax.text(0.01, 0.88, "RMSE (bp)", transform=ax.transAxes, fontsize=13, va="top", ha="left")
ax.legend(loc="upper right", fontsize=11, frameon=False)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.show()

#Plotting RMSE across tenors
cols = ["ON", "TN", "1W", "1M", "3M", "6M", "9M",
        "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]
x = np.arange(len(cols))
sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 2.5), sharey=True)
for ax, rmse, rmse_bm,  title in zip(axes, [rmse_IN, rmse_OUT],[rmse_IN_AFNS, rmse_OU_AFNS], ["In-sample", "Out-of-sample"]):
    ax.plot(x, rmse, "o-", color=colors[0], linewidth=1, markersize=4, label="Model")
    ax.plot(x, rmse_bm, "o-", color=colors[3], linewidth=1, markersize=4, label="Benchmark")
    ax.set_xticks(x)
    ax.set_xticklabels(cols, fontsize=8)
    ax.text(0.01, 0.88, title, transform=ax.transAxes,
            fontsize=12, va="top", ha="left")
axes[0].set_ylabel("RMSE (bp)")
axes[1].legend(loc="upper right", fontsize=11, frameon=False)
fig.subplots_adjust(wspace=0.05)
plt.show()


####old
rmse_tt = np.sqrt(np.nanmean((y - yfit_tt1) ** 2, axis=0)) * 1e4
for j, lab in zip(col_idx, labels):
    print(f"{lab}: RMSE filtered = {rmse_tt[j]:.2f} bp, RMSE one-step-ahead = {rmse_tt1[j]:.2f} bp")



# Save everything the 3F sensitivity calculation needs to CSV files.
import os
def constrained_params(param):
    """Same transformation as in StateSpaceModel_3f."""
    p = dict(
        k_xi=np.exp(param[0]),
        sig_xi=np.exp(param[1]),
        k_theta=np.exp(param[2]),
        theta_bar=param[3] * 1e-3,
        sig_theta=np.exp(param[4]),
        omega=np.exp(param[5]),
        rho=0.9 * (1 - 2 * np.exp(param[6]) / (1 + np.exp(param[6]))),
        sigma=np.exp(param[7]),
        lambda_xi=param[8] if len(param) > 8 else 0.0,
        lambda_theta=param[9] if len(param) > 9 else 0.0,
    )
    return {k: float(v) for k, v in p.items()}
def export_sensitivity_inputs(param_hat, t, t_J, yEster_cali, d, Z, filtered_alpha,
                              out_dir='sensitivity_inputs', OISZCMP1=None, BCE_meetings=None):
    os.makedirs(out_dir, exist_ok=True)
    dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(t)), name='Date')
    N_obs = len(dates)

    if isinstance(yEster_cali, pd.DataFrame):
        y = yEster_cali.to_numpy(float)
        mats = [str(c) for c in yEster_cali.columns]
    else:
        y = np.asarray(yEster_cali, float)
        mats = [f'm{j+1}' for j in range(y.shape[1])]
    N_mat = y.shape[1]

    # consistency checks
    assert d.shape == (N_mat, N_obs), f'd has shape {d.shape}, expected {(N_mat, N_obs)}'
    assert Z.shape[0] == N_mat and Z.shape[2] == N_obs, f'Z has shape {Z.shape}'
    assert filtered_alpha.shape[1] == N_obs, f'filtered_alpha has shape {filtered_alpha.shape}'

    # parameters
    pd.Series(constrained_params(param_hat), name='value').rename_axis('name') \
        .to_csv(os.path.join(out_dir, 'params.csv'))

    # filtered states
    state_names = ['xi', 'theta', 'J'][:filtered_alpha.shape[0]]
    pd.DataFrame(filtered_alpha.T, index=dates, columns=state_names) \
        .to_csv(os.path.join(out_dir, 'states.csv'), float_format='%.12g')

    # yields, intercepts, loadings (one file per state)
    pd.DataFrame(y, index=dates, columns=mats) \
        .to_csv(os.path.join(out_dir, 'yields.csv'), float_format='%.12g')
    pd.DataFrame(d.T, index=dates, columns=mats) \
        .to_csv(os.path.join(out_dir, 'd.csv'), float_format='%.12g')
    for k, name in enumerate(['xi', 'theta', 'J'][:Z.shape[1]]):
        pd.DataFrame(Z[:, k, :].T, index=dates, columns=mats) \
            .to_csv(os.path.join(out_dir, f'Z_{name}.csv'), float_format='%.12g')

    # jump dates
    pd.DataFrame({'Date': pd.to_datetime(np.asarray(t_J).ravel())}) \
        .to_csv(os.path.join(out_dir, 'jump_dates.csv'), index=False)

    # optional: OIS over next MP and ECB meeting dates
    if OISZCMP1 is not None:
        if isinstance(OISZCMP1, pd.DataFrame):
            ois = OISZCMP1[['Date', 'mid']] if 'Date' in OISZCMP1.columns \
                else OISZCMP1[['mid']].rename_axis('Date').reset_index()
        else:
            ois = pd.DataFrame({'Date': OISZCMP1.index, 'mid': OISZCMP1.to_numpy()})
        ois.to_csv(os.path.join(out_dir, 'ois_mp1.csv'), index=False)
    if BCE_meetings is not None:
        pd.DataFrame({'Date': pd.to_datetime(np.asarray(BCE_meetings).ravel())}) \
            .to_csv(os.path.join(out_dir, 'ecb_meetings.csv'), index=False)

    print(f'Saved sensitivity inputs to {os.path.abspath(out_dir)} '
          f'({N_obs} dates, {N_mat} maturities, {filtered_alpha.shape[0]} states)')

######## NOT USED other optimizer ########
iteration = [0]

def show_progress(x):
    iteration[0] += 1
    print(f"iteration {iteration[0]}: -loglik = {neg_loglik(x, t, T, t_J, y):.4f}")

start = time.time()
result_BFGS = minimize(
    neg_loglik,
    param,
    args=(t, T, t_J, y),
        method='BFGS',
        callback=show_progress,
        options={'maxiter': 500}
    )
end = time.time()

print(f"time: {(end - start) / 60:.1f} min")
print(result_BFGS.message)
print("estimated param:", result_BFGS.x)

start = time.time()
result_2 = minimize(
    neg_loglik,
    param,
    args=(t, T, t_J, y),
    method='Nelder-Mead',
     options={'maxiter': 1500, 'xatol': 1e-8, 'fatol': 1e-6, 'disp': True})
end = time.time()

print(result.success, result.message)
print("Final -loglik:", result.fun)
param_hat = result.x



#-------------------------------- TEST NOT USED --------------------------------
def StateSpaceModel_3f(param, t, T, t_J):
    N_obs, N_mat = T.shape
    N_states = 3                                    # xi, theta, r

    # --- parameters ---
    kappa_xi = float(np.exp(param[0])); sigma_xi = float(np.exp(param[1]))
    kappa_theta = float(np.exp(param[2])); theta_bar = float(param[3] * 1e-3)
    sigma_theta = float(np.exp(param[4])); omega = float(np.exp(param[5]))
    rho = float(0.9 * (1 - 2 * np.exp(param[6]) / (1 + np.exp(param[6]))))
    sigma = float(np.exp(param[7]))
    lambda_xi, lambda_theta = (0.0, 0.0) if len(param) == 8 else (float(param[8]), float(param[9]))
    a = (1.0, 0.0); a_vec = np.array(a)

    # --- containers (zeros: nothing left undefined) ---
    d = np.zeros((N_mat, N_obs))
    Z = np.zeros((N_mat, N_states, N_obs))
    Sigma = np.repeat((sigma * np.identity(N_mat))[:, :, None], N_obs, axis=2)
    b = np.zeros((N_states, N_obs))
    M = np.zeros((N_states, N_states, N_obs))
    Omega = np.zeros((N_states, N_states, N_obs))

    dt = np.diff(t) / np.timedelta64(1, 'D') / 360
    dt = np.append(dt, dt[-1])

    # delta_{i+1}: an effective date in (t_i, t_{i+1}]   (t_J sorted, = meeting + 6)
    counts = np.searchsorted(t_J, t, side='right')
    jump_next = np.append(np.diff(counts) > 0, False)

    for i in range(N_obs):
        # ---- measurement at t_i ----
        for j in range(N_mat):
            A, z = computeYieldLoadings(t[i], T[i, j], t_J, a, omega, kappa_xi, kappa_theta,
                                        rho, sigma_xi, sigma_theta, theta_bar)   # uses (t < t_J) & (t_J < T)
            d[j, i] = A
            Z[j, 0:2, i] = z
            Z[j, 2, i] = 1.0

        # ---- transition t_i -> t_{i+1} ----
        mu = mu_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, theta_bar, dt[i])
        Lambda = Lambda_cal(kappa_xi, kappa_theta, dt[i])
        h = np.linalg.cholesky(Q_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, dt[i]))

        M[0:2, 0:2, i] = Lambda
        b[0:2, i] = mu
        Omega[0:2, 0:2, i] = h
        M[2, 2, i] = 1.0
        if jump_next[i]:
            M[2, 0:2, i] = a_vec @ Lambda
            b[2, i] = a_vec @ mu
            Omega[2, 0:2, i] = a_vec @ h
            Omega[2, 2, i] = omega

    # ---- initial state ----
    Xbar_P = Xbar_P_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, theta_bar)
    a_int = np.append(Xbar_P, 0)
    S = stationary_cov_2f(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta)
    P_int = np.zeros((3, 3))
    P_int[:2, :2] = S
    P_int[2, 2] = omega ** 2
    return a_int, P_int, d, Z, Sigma, b, M, Omega
param = np.array([0.4083, -5.4323, 0.3059, 0.2, -5.7018, -6.1787, 10.8253, -7.5671, 0, 0])


#from old calibration with period 2019-2025
param_start = np.array([ 3.57120097e-01, -5.62220768e+00,  3.37556789e-01,  1.78468179e-01,
       -5.82695839e+00, -6.95267949e+00,  1.08256756e+01, -7.81514215e+00,
        4.06485682e-02, -4.42515013e-03])

# prints progress after each iteration so you can see it is working
iteration = [0]
def show_progress(x):
    iteration[0] += 1
    print(f"iteration {iteration[0]}: -loglik = {neg_loglik(x, t, T, t_J, y):.4f}")

start = time.time()
result = minimize(
    neg_loglik,
    param,
    args=(t, T, t_J, y),
    method='L-BFGS-B',
    callback=show_progress,
    options={'maxiter': 500}
)
end = time.time()

print(f"time: {(end - start) / 60:.1f} min")
print(result.message)
print("estimated param:", result.x)
param_hat_test = result.x
param_hat_test = np.array([ 4.47306763e-01, -5.18461013e+00,  2.36786703e-01,  2.30852526e-01,
       -5.56147654e+00, -6.76573643e+00,  1.08263216e+01, -7.68416552e+00,
        1.62628226e-02, -1.72221028e-03])

#now we have the callibrated estimates, now we want to plot the term structures:
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_hat_test, t, T, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,
                                                                                  P_int)
