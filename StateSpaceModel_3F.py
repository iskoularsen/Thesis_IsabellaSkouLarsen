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
param = np.array([ 0.41184471507220344, ])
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
    #a_int = np.append(Xbar_P, 0)
    a_int = np.append(Xbar_P, 0.035)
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
param0 = np.array([0.4083, -5.4323, 0.3059, 0.2, -5.7018, -6.1787, 10.8253, -7.5671, 0, 0])

# prints progress after each iteration so you can see it is working
iteration = [0]
def show_progress(x):
    iteration[0] += 1
    print(f"iteration {iteration[0]}: -loglik = {neg_loglik(x, t_y_np, matZC_Estr_cali_np, t_J_np, yEster_cali.to_numpy()):.4f}")

#####################################################
#################### CALIBRATION ####################
#####################################################

start = time.time()
result= minimize(neg_loglik,param_hat_whole, args=(t, T, t_J, y), method='L-BFGS-B', options={'maxiter': 500})
end = time.time()

print(f"time: {(end - start) / 60:.1f} min")
print(result.message)
print("estimated param:", result.x)
param_hat_whole = result.x
natural_pam_whole  = to_natural(param_hat_whole)
param_hat_whole = np.array([-0.80611067 ,-6.17217923 , 0.45352228 , 0.46072414, -4.77453381, -6.31261198,
 10.82185984, -7.48965285 , 0.08507652 ,-0.35124194])
param_hat_whole_old = np.array([ 3.95101376e-01, -5.74406434e+00, -7.13305639e-01,  4.40592678e-01,
       -6.11833760e+00, -6.36050572e+00,  1.08249816e+01, -7.48559381e+00,
        8.95115284e-03, -2.76314268e-03])
param_hat_whole_nolag =result_nolag.x

##### getting standard errors ########
import numdifftools as nd

args = (t, T, t_J, y)
p_hat = result.x.copy()                       # raw (optimiser) parameters
free = [i for i in range(len(p_hat)) if i != 6]   # leave out rho (index 6)
def f_free(q):
    p = p_hat.copy(); p[free] = q
    return neg_loglik(p, *args)
q_hat = p_hat[free]
step = 1e-4 * np.maximum(np.abs(q_hat), 1e-2)
H = nd.Hessian(f_free, step=step)(q_hat)
print("eigenvalues:", np.linalg.eigvalsh(H))   # should all be > 0
cov_raw = np.linalg.inv(H)
se_raw = np.sqrt(np.diag(cov_raw))
# --- delta method: diagonal Jacobian of to_natural ---
def dnatural(p):
    s = np.exp(p[6]) / (1 + np.exp(p[6]))
    return np.array([np.exp(p[0]), np.exp(p[1]), np.exp(p[2]), 1e-3, np.exp(p[4]),
                     np.exp(p[5]), -1.8 * s * (1 - s), np.exp(p[7]), 1.0, 1.0])

nat_hat = to_natural(p_hat)
J = dnatural(p_hat)[free]
se_nat = np.abs(J) * se_raw
# --- 95% CI: build in raw space, then transform the endpoints ---
lo_raw, hi_raw = q_hat - 1.96 * se_raw, q_hat + 1.96 * se_raw
p_lo, p_hi = p_hat.copy(), p_hat.copy()
p_lo[free], p_hi[free] = lo_raw, hi_raw
ci_lo, ci_hi = to_natural(p_lo)[free], to_natural(p_hi)[free]   # all monotone increasing (rho excluded)
names = ["kappa_xi", "sigma_xi", "kappa_theta" ,"Theta bar ", "sigma_theta", "omega", "rho", "sigma", "lambda_xi", "lambda_theta"]
# put your names here in the order of to_natural; p3 is the one scaled by 1e-3 (presumably theta_bar)
tab = pd.DataFrame({"estimate": nat_hat[free], "se": se_nat,
                    "ci_low": ci_lo, "ci_high": ci_hi}, index=[names[i] for i in free])
print(tab)

##############

#now we have the callibrated estimates, now we want to plot the term structures:
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_hat_whole, t, T, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,P_int)

export_sensitivity_inputs( param_hat_whole, t, t_J, y, d, Z, filtered_alpha,
                              out_dir='sensitivity_inputs')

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
err_tt1 = y - yfit_tt1
rmse_1step_all = np.sqrt(np.nanmean(innovations.T ** 2)) * 1e4

v = innovations.T                                   # (N_obs, N_mat), assuming innovations is (N_mat, N_obs)
assert v.shape == y.shape
burn = 1
rmse_tt1_3F = np.sqrt(np.nanmean(v[burn:] ** 2, axis=0)) * 1e4


########## exploratory ########
# forecast subperiod analysis
param_period_fc =
dates = pd.DatetimeIndex(pd.to_datetime(t))
index1 = dates.searchsorted("2026-01-05")
T_period_fc = T[:index1,]
t_period1_fc = t[:index1]
y_period1_fc = y[:index1,]
start = time.time()
result_period_fc = minimize(neg_loglik,param_hat_whole, args=(t_period1_fc, T_period_fc, t_J, y_period1_fc), method='L-BFGS-B', options={'maxiter': 500})
end = time.time()
print(result_period_fc.x)
print(f"time: {(end - start) / 60:.1f} min")
print(time.message)
print("estimated param:", time.x)
param_period_fc = result_period_fc.x

last = window_ends[-1]
train = slice(0, last + 1)
args = (t, T, t_J, y)

nll_old = neg_loglik(params_by_end[last], *args)   # from the warm-start chain
nll_new = neg_loglik(param_hat_whole, *args)            # from the full-sample start
print(f"old: {-nll_old:.1f}   new: {-nll_new:.1f}   improvement: {nll_old - nll_new:.1f}")
########## exploratory ########

################ subperiod analysis ###################
#first period is from the begining to 02-10-2020
dates = pd.DatetimeIndex(pd.to_datetime(t))
index1 = dates.searchsorted("2020-10-03")
T_period1 = T[0:index1,]
t_period1 = t[0:index1]
y_period1 = y[0:index1,]

start = time.time()
result_period1 = minimize(neg_loglik,param_period1, args=(t_period1, T_period1, t_J, y_period1), method='L-BFGS-B', callback=show_progress, options={'maxiter': 500})
end = time.time()
print(f"time: {(end - start) / 60:.1f} min")
print(result_period1.message)
print("estimated param:", result_period1.x)
param_period1= result_period1.x
natural_pam_p1 = to_natural(param_period1)

#first test starting with period 2 parameters likelihood: -586301
res = nparray([-4.12705781e-01, -6.36858106e+00, -4.12339975e-01,  4.35952640e-01,
       -5.77358484e+00, -6.30675480e+00,  1.08250534e+01, -7.53151591e+00,
        5.77631705e-02, -5.75610646e-03])


param_period1_restr = np.array([-4.38157329e+00, -6.31808990e+00, -4.23042453e-01,  4.53077522e-01,
       -5.75236848e+00, -6.16403399e+00,  1.08203127e+01, -7.53135144e+00,
       -4.47489354e-03, -1.69029142e-01])
param_period1 = np.array([-9.84907166e-01, -6.25976270e+00,  7.61728607e-02,  5.80110307e-01,
       -5.51363569e+00, -6.15372667e+00,  1.08222412e+01, -7.54573062e+00,
       -5.38309109e-03, -4.60647450e-02])
#fitting values to get rsme
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_period1, t_period1, T_period1, t_J)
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

#one step ahread rmse
v = innovations_2.T
burn = 1
rmse_tt1_3F_period2 = np.sqrt(np.nanmean(v[burn:] ** 2, axis=0)) * 1e4


####### Columns of y for the target maturities #######
col_idx = [8, 9, 10, 11]   # 1M, 1Y, 3Y, 10Y in the order of ESTRZY
labels = ['ON', 'TN', '1W', '1M']
print("Columns used:", [yEster_cali.columns[j] for j in col_idx])
print("Tenor (years, ACT/360) on first date:", np.round(tenor_years.iloc[0,0:4], 3))

########## PLOTS ############
# ---- plotting the fittet values y againt the observed y -----
import matplotlib.dates as mdates
import seaborn as sns
#4000
sns.set_style("whitegrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())
col_idx = [15, 16]      # ON, 10Y
labels = ["9Y", "10Y"]
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for ax, j, lab in zip(axes, col_idx, labels):
    ax.plot(dates[:], y[:, j], color=colors[3], linewidth=1, label=r"$y_t$")
    ax.plot(dates[:], yfit_tt[:, j], color=colors[0], linewidth=1, label=r"$\hat{y}_{t|t}$")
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
ax.plot(dates, filtered_alpha[2, :], color=colors[0], linewidth=1)
ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
ax.text(0.01, 0.92, r"$r_t$", transform=ax.transAxes,fontsize=14, va="top", ha="left")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.show()

#together
sns.set_style("whitegrid")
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
result_period_IO = minimize(neg_loglik,param_hat_whole, args=(t_period_IO, T_period_IO, t_J, y_period_IO), method='L-BFGS-B', options={'maxiter': 500})
end = time.time()
print(f"time: {(end - start) / 60:.1f} min")
print(result_period_IO.message)
print("estimated param:", result_period_IO.x)
param_periodIQ = result_period_IO.x
param_periodIQ = np.array([-0.75541171, -6.13163082,  0.39182903,  0.50820195, -4.7475926 ,
       -6.32158518, 10.82176831, -7.47360486,  0.08606187, -0.34673265])
param_periodIQ_old = np.array([ 3.17564390e-01, -5.78845189e+00, -6.39621204e-01,  4.79853818e-01,
       -6.00239996e+00, -6.35885007e+00,  1.08248450e+01, -7.47469872e+00,
        1.20062688e-02, -4.04833597e-03])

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
sns.set_style("whitegrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())
pal = sns.color_palette("Paired")
c_ind = pal[2]

fig, ax = plt.subplots(figsize=(14, 2.5))
for rmse, c, lab in [(rmse_IO, colors[0], "Model"), (rmse_IO_AFNS, c_ind, "Benchmark")]:
#for rmse, c, lab in [(rmse_IO, colors[0], "Model")]:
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
    ax.plot(x, rmse_bm, "o-", color=c_ind, linewidth=1, markersize=4, label="Benchmark")
    ax.set_xticks(x)
    ax.set_xticklabels(cols, fontsize=8)
    ax.text(0.01, 0.88, title, transform=ax.transAxes,
            fontsize=12, va="top", ha="left")
axes[0].set_ylabel("RMSE (bp)")
axes[1].legend(loc="upper right", fontsize=11, frameon=False)
fig.subplots_adjust(wspace=0.05)
plt.show()


#################################
####### event day analysis ######
#################################
def event_rmse(err, meeting_dates, k_min=-5, k_max=10):
    """RMSE of residuals in event time around ECB meetings (bp)."""
    err = err.sort_index()
    dates = err.index
    blocks = []
    for m in pd.to_datetime(meeting_dates):
        i0 = dates.searchsorted(m)                      # meeting day (or next available date)
        if i0 >= len(dates) or dates[i0] != m:
            continue                                    # skip meetings not in the sample
        idx = np.arange(i0 + k_min, i0 + k_max + 1)
        idx = idx[(idx >= 0) & (idx < len(dates))]
        b = err.iloc[idx].copy()
        b["k"] = idx - i0                               # event day relative to the meeting
        b["meeting"] = m
        blocks.append(b)
    ev = pd.concat(blocks)
    sq = ev.drop(columns="meeting").set_index("k") ** 2

    by_k_tenor = sq.groupby(level=0).mean() ** 0.5 * 1e4             # rows k, columns tenors
    by_k = sq.groupby(level=0).mean().mean(axis=1) ** 0.5 * 1e4      # per k, across tenors
    by_tenor = sq.mean() ** 0.5 * 1e4                                # per tenor, across k
    total = np.sqrt(np.nanmean(sq.values)) * 1e4                     # overall
    return by_k_tenor, by_k, by_tenor, total, ev

# residuals: y - y_hat for each model, on the same dates and tenors
err_model = y - yfit_IO
err_afns  = y - yfit_IO_AFNS

tenors = ["ON", "TN", "1W", "1M", "3M", "6M", "9M", "1Y", "2Y", "3Y",
          "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]

err_m_df = pd.DataFrame(err_model[index1:index_IO, :],
                        index=dates[index1:index_IO], columns=tenors)
err_a_df = pd.DataFrame(err_afns[index1:index_IO, :],
                        index=dates[index1:index_IO], columns=tenors)

meeting_dates = raw_ECB_meetings.iloc[:,0]
kt_m, k_m, ten_m, tot_m, ev_m = event_rmse(err_m_df, meeting_dates)
kt_a, k_a, ten_a, tot_a, ev_a = event_rmse(err_a_df, meeting_dates)
print(pd.DataFrame({"Model": k_m, "AFNS": k_a}).round(1))
print(pd.DataFrame({"Model": ten_m, "AFNS": ten_a}).round(1))
print(f"Overall: model {tot_m:.1f} bp, AFNS {tot_a:.1f} bp")
ten_sel = ["ON", "1W", "3M", "1Y", "2Y", "10Y"]
days = list(range(-2, 7))
tab = pd.concat({"Model": kt_m.loc[days, ten_sel],
                 "AFNS":  kt_a.loc[days, ten_sel]}, axis=1).round(1)
print(tab)

############ period 1 test ##############
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_period1, t, T, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,P_int)
N_obs, N_mat = y.shape
yfit_IO_p1 = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_IO_p1[i, :] = d[:, i] + Z[:, :, i] @ filtered_alpha[:, i]
rmse_IN_p1 = np.sqrt(np.nanmean((y[0:index1,] - yfit_IO_p1[0:index1,]) ** 2, axis=0)) * 1e4
rmse_OUT_p1 = np.sqrt(np.nanmean((y[index1:,] - yfit_IO_p1[index1:,]) ** 2, axis=0)) * 1e4

#plotting RMSE across time
rmse_IO_p1 = np.sqrt(np.nanmean((y - yfit_IO_p1) ** 2, axis=1)) * 1e4
sns.set_style("darkgrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())

fig, ax = plt.subplots(figsize=(14, 2.5))
for rmse, c, lab in [(rmse_IO_p1, colors[0], "Model"), (rmse_IO_AFNS_p1, colors[3], "Benchmark")]:
    ax.plot(dates[3200:index1], rmse[3200:index1], color=c, linewidth=1, label=lab)
    ax.plot(dates[index1 - 1:], rmse[index1 - 1:], color=c, linewidth=1, alpha=0.4)

ax.axvline(dates[index1], color="grey", linestyle="--", linewidth=0.8)
ax.text(0.01, 0.88, "RMSE (bp)", transform=ax.transAxes, fontsize=13, va="top", ha="left")
ax.legend(loc="upper right", fontsize=11, frameon=False)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.show()


###### sesitivity analysis #######
dates = pd.DatetimeIndex(pd.to_datetime(t))
index_sens = dates.searchsorted("2019-11-07")
T_sens = T[index_sens:,]
t_sens = t[index_sens:]
y_sens= y[index_sens:,]
start = time.time()
result_sens = minimize(neg_loglik,param_period2, args=(t_sens, T_sens, t_J, y_sens), method='L-BFGS-B', options={'maxiter': 500})
end = time.time()
print(f"time: {(end - start) / 60:.1f} min")
print(result_sens.message)
print("estimated param:", result_sens.x)
param = np.array([ 3.41738582e-01, -5.66647872e+00 , 3.20993273e-01 , 1.88660040e-01,
 -5.91625031e+00, -6.95345526e+00,  1.08253604e+01, -7.91425493e+00,
  1.00649240e-01 ,-5.71844570e-03])
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param, t_sens, T_sens, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y_sens, d, Z, Sigma, b, M, Omega, a_int,P_int)

def param_to_series(param):
    p = np.asarray(param, float)
    vals = {
        "k_xi":         np.exp(p[0]),
        "sig_xi":       np.exp(p[1]),
        "k_theta":      np.exp(p[2]),
        "theta_bar":    p[3] * 1e-3,
        "sig_theta":    np.exp(p[4]),
        "omega":        np.exp(p[5]),
        "rho":          0.9 * (1 - 2 * np.exp(p[6]) / (1 + np.exp(p[6]))),
        "sigma":        np.exp(p[7]),
        "lambda_xi":    p[8],
        "lambda_theta": p[9],
    }
    s = pd.Series(vals, name="value")
    s.index.name = "name"
    return s

params_paper = param_to_series(param)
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
                              out_dir='sensitivity_inputs'):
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
