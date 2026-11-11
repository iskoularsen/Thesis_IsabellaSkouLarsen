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
    rho = 0.9*(1-2*np.exp(param[6])/(1+np.exp(param[6])))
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


#def neg_loglik(param, t, T, t_J, y):
#    try:
#        a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param, t, T, t_J)
#        loglik, *_ = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int, P_int)
#    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
#        return 1e10   # penalize numerically broken parameter regions instead of crashing
#
#    if not np.isfinite(loglik):
#        return 1e10
#
#    return -loglik

# start values (note: theta_bar is now 0.2 instead of 0.0002 because of the 1e-3 scaling)
param = np.array([0.4083, -5.4323, 0.3059, 0.2, -5.7018, -6.1787, 10.8253, -7.5671, 0, 0])

# prints progress after each iteration so you can see it is working
iteration = [0]
def show_progress(x):
    iteration[0] += 1
    print(f"iteration {iteration[0]}: -loglik = {neg_loglik(x, t, T, t_J, y):.4f}")

start = time.time()
result = minimize(
    neg_loglik,
    param_hat,
    args=(t, T, t_J, y),
    method='L-BFGS-B',
    callback=show_progress,
    options={'maxiter': 500}
)
end = time.time()

print(f"time: {(end - start) / 60:.1f} min")
print(result.message)
print("estimated param:", result.x)
param_hat = result.x
param_hat_1 = np.array([ 3.57120097e-01, -5.62220768e+00,  3.37556789e-01,  1.78468179e-01,
       -5.82695839e+00, -6.95267949e+00,  1.08256756e+01, -7.81514215e+00,
        4.06485682e-02, -4.42515013e-03])

#now we have the callibrated estimates, now we want to plot the term structures:
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_hat_1, t, T, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,
                                                                                  P_int)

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

#--One-step-ahead fit: y_hat_{t|t-1} = d_t + Z_t a_{t|t-1}  (info up to t-1)--
#innovations are v_t = y_t - d_t - Z_t a_{t|t-1}, so the prediction is y_t - v_t
yfit_tt1 = y - innovations.T


####### Columns of y for the target maturities #######
col_idx = [0, 1, 2, 3]   # 1M, 1Y, 3Y, 10Y in the order of ESTRZY
labels = ['ON', 'TN', '1W', '1M']
print("Columns used:", [yEster_cali.columns[j] for j in col_idx])
print("Tenor (years, ACT/360) on first date:", np.round(mat_Estr_cali.iloc[0, col_idx].to_numpy(), 3))

#-----plot-------

#to seee timing dates:
import matplotlib.dates as mdates

# Filter 2022
df = pd.DataFrame({
    'Date': t_y.to_numpy(),
    'y_ON': np.asarray(y)[:, 0],
    'yfit_ON': yfit_tt[:, 0],
})
df22 = df[(df['Date'] >= '2022-08-01') & (df['Date'] <= '2022-12-31')]
tJ22 = t_J[(t_J >= '2022-08-01') & (t_J <= '2022-12-31')]

fig, ax = plt.subplots(figsize=(20, 6))
ax.plot(df22['Date'], df22['y_ON'], marker='.', label='Observed ON yield')
ax.plot(df22['Date'], df22['yfit_ON'], marker='.', label='Filtered ON yield')
for d_ in tJ22:
    ax.axvline(d_, color='red', ls='--')

ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%m'))
plt.xticks(rotation=90, fontsize=8)
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()



yfit_on = pd.Series(yfit_tt[:,0], index=t_y.values)
yfit22 = yfit_on[(yfit_on.index >= '2022-08-01') & (yfit_on.index <= '2022-12-31')]

fig, ax = plt.subplots(figsize=(30, 6))
ax.plot(df22['Date'], df22['EURESTROISZCONPOINTZEROYIELD'], marker='.', label='ON yield')
ax.plot(yfit22.index, yfit22.values, marker='.', label='Filtered ON yield')
for d in tJ22:
    ax.axvline(d, color='red', ls='--')
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%m'))
plt.xticks(rotation=90, fontsize=6)
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()


# ---- other plot -----
import matplotlib.pyplot as plt
dates = pd.to_datetime(t)
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for ax, j, lab in zip(axes.flat, col_idx, labels):
    ax.plot(dates, y[:, j], 'k-', lw=1.0, label='Observed')
    ax.plot(dates, yfit_tt[:, j], 'b-', lw=1.0, label=r'Filtered fit $Z_t a_{t|t} + d_t$')
  #  ax.plot(dates, yfit_tt1[:, j], 'r--', lw=0.8, label=r'One-step-ahead $Z_t a_{t|t-1} + d_t$')
    ax.set_title(lab)
    ax.grid(True, alpha=0.3)
axes[0, 0].legend(loc='best', fontsize=8)
fig.tight_layout()
plt.show()

rmse_tt = np.sqrt(np.nanmean((y - yfit_tt) ** 2, axis=0)) * 1e4
rmse_tt1 = np.sqrt(np.nanmean((y - yfit_tt1) ** 2, axis=0)) * 1e4
for j, lab in zip(col_idx, labels):
    print(f"{lab}: RMSE filtered = {rmse_tt[j]:.2f} bp, RMSE one-step-ahead = {rmse_tt1[j]:.2f} bp")



# Save everything the 3F sensitivity calculation needs to CSV files.
""""
Files written (all in out_dir):
    params.csv          name,value   (constrained parameters, same transforms as StateSpaceModel_3f)
    states.csv          Date, xi, theta, J            filtered state a_{t|t}  (= MATLAB State)
    yields.csv          Date, 17 maturities           observed Ester zero yields (decimal)
    d.csv               Date, 17 maturities           measurement intercept d_t
    Z_xi.csv            Date, 17 maturities           loading on xi
    Z_theta.csv         Date, 17 maturities           loading on theta
    Z_J.csv             Date, 17 maturities           loading on the jump state
    jump_dates.csv      Date                          t_J
    ois_mp1.csv         Date, mid                     (only if OISZCMP1 is given)
    ecb_meetings.csv    Date                          (only if BCE_meetings is given)
"""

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
    method='Nelder-Mead',  # derivative-free — robust to the occasional blow-up region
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
