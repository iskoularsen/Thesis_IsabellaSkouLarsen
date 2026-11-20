import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from Helper_function import Van_loan
from StateSpaceModel_3F import kalman_filter_loglik
import time
from scipy.optimize import minimize

#Paramenter values, indep: 11, corr: 20
N_PARAMS_AFNS = {"independent": 11, "correlated": 20}


p0_ind = np.array([-0.515001, -2.505926, -1.554003, 0.209450, 0.0710, -0.0282,
                   -0.0093, -5.278515, -4.509860, -3.634391, -7.600902])
p0_corr = np.array([ -0.193100, 5.2740,   9.0130, -10.7100, -0.2848,   0.5730, -0.5528,
                     -37.3100, -66.7700,  80.0900, 0.0794,  -0.0396,  -0.0279, -4.173388,
                     -0.0013, -4.448166, -0.1641, -0.0590, -9.210340, -7.600902])

def unpack_params_AFNS(param_NS, Modeltype):
    if Modeltype not in N_PARAMS_AFNS:
        raise ValueError(f"Unknown Modeltype: {Modeltype!r}")
    param_NS = np.asarray(param_NS, dtype=float).ravel()
    if param_NS.size != N_PARAMS_AFNS[Modeltype]:
        raise ValueError(f"{Modeltype}: expected {N_PARAMS_AFNS[Modeltype]} params, got {param_NS.size}")

    lamda_NS = np.exp(param_NS[0])

    if Modeltype == "independent":
        KP_NS = np.diag(np.exp(param_NS[1:4]))
        thetaP_NS = param_NS[4:7]
        Sigma_NS = np.diag(np.exp(param_NS[7:10]))
    else:
        KP_NS = param_NS[1:10].reshape(3, 3)
        thetaP_NS = param_NS[10:13]
        Sigma_NS = np.array([[np.exp(param_NS[13]), 0.0,                  0.0],
                             [param_NS[14],         np.exp(param_NS[15]), 0.0],
                             [param_NS[16],         param_NS[17],         np.exp(param_NS[18])]])

    Sigma_xi_NS = np.exp(param_NS[-1])

    return lamda_NS, KP_NS, thetaP_NS, Sigma_NS, Sigma_xi_NS

def NS_trans_loadings(KP_NS,Sigma_NS, thetaP_NS, dt):
    Lambda_NS, Q_NS = Van_loan(dt, KP_NS, Sigma_NS)
    mu_NS = (np.identity(3)-Lambda_NS) @ thetaP_NS
    return  Lambda_NS, Q_NS, mu_NS

def AFNS_adj_term(lamda_NS, Sigma_NS, tau):
    SS = Sigma_NS @ Sigma_NS.T
    A , B , C = SS[0,0], SS[1,1], SS[2,2]
    D , E , F = SS[0, 1], SS[0, 2], SS[1, 2]

    exp1 = np.exp(-lamda_NS * tau)
    exp2 = np.exp(-2 * lamda_NS * tau)
    exp1_frac = (1-exp1) / tau
    exp2_frac = (1-exp2) / tau

    I_1 = A*tau**2/6
    I_2 = B * (1/(2*lamda_NS**2) - exp1_frac/lamda_NS**3 + exp2_frac/(4*lamda_NS**3))
    I_3 = C * (1/(2*lamda_NS**2) + exp1/lamda_NS**2 - tau*exp2/(4*lamda_NS) - 3*exp2/(4*lamda_NS**2) - 2*exp1_frac/lamda_NS**3 + 5*exp2_frac/(8*lamda_NS**3))
    I_4 = D * (tau/(2*lamda_NS) + exp1/lamda_NS**2 - exp1_frac/lamda_NS**3)
    I_5 = E * (3*exp1/lamda_NS**2 + tau/(2*lamda_NS) + tau*exp1/lamda_NS - 3*exp1_frac/lamda_NS**3)
    I_6 = F * ( 1/lamda_NS**2 + exp1/lamda_NS**2 - exp2/(2*lamda_NS**2) - 3*exp1_frac/lamda_NS**3 + 3*exp2_frac/(4*lamda_NS**3))

    integral = I_1 + I_2 + I_3 + I_4 + I_5 + I_6

    return integral

def measurementLoadings_AFNS(tau, lamda_NS):
    slope = (1-np.exp(-lamda_NS*tau))/(lamda_NS*tau)
    curvature =  slope - np.exp(-lamda_NS*tau)
    return np.column_stack([np.ones_like(tau), slope, curvature])


#from calibration_AFNS
T = matZC_Estr_cali_np
t = t_y_np


def StateSpacemodel_AFNS(param_NS, t, T, Modeltype):
    N_obs = T.shape[0]  # number of observations
    N_mat = T.shape[1]  # number of maturities
    N_states = 3

    # measurement matrices
    A = np.full((N_mat, N_obs), np.nan)
    B = np.full((N_mat, N_states, N_obs), np.nan)

    # transition matrices
    b = np.full((N_states, N_obs), np.nan)
    M = np.full((N_states, N_states, N_obs), np.nan)
    Omega = np.full((N_states, N_states, N_obs), np.nan)

    #correct parameters
    lamda_NS, KP_NS, thetaP_NS, Sigma_NS, Sigma_xi_NS = unpack_params_AFNS(param_NS, Modeltype)

    ACT365 = 365
    dt = np.diff(t) / np.timedelta64(1, 'D') / ACT365
    dt = np.append(dt, dt[-1])

    H_chol = Sigma_xi_NS * np.eye(N_mat)
    H_chol = np.broadcast_to(H_chol[:, :, None], (N_mat, N_mat, N_obs))

    for i in range(N_obs):
        # measurement matrices
        tau = (T[i, :] - t[i]) / np.timedelta64(1, 'D') / ACT365
        B[:, :, i] = measurementLoadings_AFNS(tau, lamda_NS)
        A[:, i] = - AFNS_adj_term(lamda_NS, Sigma_NS, tau)

        # transition matrices
        Lambda_NS, Q_NS, mu_NS = NS_trans_loadings(KP_NS, Sigma_NS, thetaP_NS, dt[i])
        b[:, i] = mu_NS
        M[:, :, i] = Lambda_NS
        Omega[:, :, i] = np.linalg.cholesky(Q_NS)  # Cholesky decomposition of Q_NS

    a_int = thetaP_NS
    Sigma_int = solve_continuous_lyapunov(KP_NS,Sigma_NS @ Sigma_NS.T)

    return a_int, Sigma_int, A, B, H_chol, b, M , Omega

start = time.time()
a_int, Sigma_int, A, B, H, b, M , Omega = StateSpacemodel_AFNS(p0_ind, t, T, "independent")
end = time.time()
print(end-start)

y = yEster_cali.to_numpy()

def negloglik_AFNS(param_NS, y, t, T, Modeltype):
    # stationarity condition: all real part of eigenvalues of KP_NS must be positive
    _, KP_NS, _, _, _ = unpack_params_AFNS(param_NS, Modeltype)
    if np.min(np.real(np.linalg.eigvals(KP_NS))) <= 1e-8:
        return 1e10

    try:
        a_int, P_int, A, B, H_chol, b, M, Omega = StateSpacemodel_AFNS(param_NS, t, T, Modeltype)
        loglik, *_ = kalman_filter_loglik(y, A, B, H_chol, b, M, Omega, a_int, P_int)
    except np.linalg.LinAlgError:
        return 1e10

    return -loglik if np.isfinite(loglik) else 1e10


##-------- initial values -------
y_bar = y.mean(axis=0)
theta0 = np.array([y_bar[-1],
                   y_bar[0] - y_bar[-1],
                   2 * y_bar[round(len(y_bar) / 2) - 1] - y_bar[0] - y_bar[-1]])

p0_ind = np.concatenate([[np.log(0.7)],
                                np.log([0.08, 0.20, 1.20]),
                                theta0,
                                np.log([0.01, 0.01, 0.01]),
                                [np.log(1e-3)]])

KP0 = np.diag([0.05, 0.40, 1.20])
p0_corr = np.concatenate([[np.log(0.7)], KP0.ravel(),  theta0, [np.log(0.01), 0.0, np.log(0.01), 0.0, 0.0, np.log(0.01)],
                                 [np.log(1e-3)]])


iteration = [0]
def show_progress(x):
    iteration[0] += 1
    print(f"iteration {iteration[0]}: -loglik = {negloglik_AFNS(x, y, t, T, "independent"):.4f}")

#####################################################
#################### CALIBRATION ###################
#####################################################
T = matZC_Estr_cali_np
t = t_y_np
y = yEster_cali.to_numpy()

#independent
start = time.time()
result_AFNS_whole_ind = minimize( negloglik_AFNS, p0_ind, args=(y, t, T, "independent"), method='L-BFGS-B', options={'maxiter': 500})
end = time.time()
param_AFNS_whole_ind = result_AFNS_whole_ind.x

#correlated
start = time.time()
result_AFNS_whole_corr = minimize( negloglik_AFNS, p0_corr, args=(y, t, T, "correlated"), method='L-BFGS-B', options={'maxiter': 500})
end = time.time()
param_AFNS_whole_corr = result_AFNS_whole_corr.x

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
result_IO_AFNS = minimize( negloglik_AFNS, param_IO_AFNS, args=(y_period_IO, t_period_IO, T_period_IO, "independent"), method='L-BFGS-B', options={'maxiter': 500})
end = time.time()
print(f"time: {(end - start) / 60:.1f} min")
print(result_IO_AFNS.message)
print("estimated param:", result_IO_AFNS.x)
param_IO_AFNS = result_IO_AFNS.x
param_IO_AFNS= np.array([-6.48446388e-01, -2.79514462e+00, -2.45093924e+00, -1.96080998e+00,
        2.86515866e-02, -3.25677788e-03, -1.57677930e-02, -5.83519512e+00,
       -5.42994586e+00, -4.17755656e+00, -7.23506462e+00])
param_IO_AFNS_old = np.array([-6.43985792e-01, -2.79335978e+00, -2.44896198e+00, -1.96177795e+00,
        2.85152381e-02, -3.34182444e-03, -1.53227717e-02, -5.84544992e+00,
       -5.45815796e+00, -4.18409838e+00, -7.22723676e+00])
#not using this we fit the whole period
a_int, P_int, A, B, H_chol, b, M, Omega = StateSpacemodel_AFNS(param_IO_AFNS, t, T, "independent")
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, A, B, H_chol, b, M, Omega, a_int, P_int)
N_obs, N_mat = y.shape
yfit_IO_AFNS = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_IO_AFNS[i, :] = A[:, i] + B[:, :, i] @ filtered_alpha[:, i]
rmse_IN_AFNS = np.sqrt(np.nanmean((y[0:index_IO,] - yfit_IO_AFNS[0:index_IO,]) ** 2, axis=0)) * 1e4
rmse_OU_AFNS = np.sqrt(np.nanmean((y[index_IO:,] - yfit_IO_AFNS[index_IO:,]) ** 2, axis=0)) * 1e4
rmse_IO_AFNS = np.sqrt(np.nanmean((y - yfit_IO_AFNS) ** 2, axis=1)) * 1e4

########## PERIOD 1 ANALYSIS ###########
dates = pd.DatetimeIndex(pd.to_datetime(t))
index1 = dates.searchsorted("2020-10-03")
T_period1 = T[0:index1,]
t_period1 = t[0:index1]
y_period1 = y[0:index1,]
start = time.time()
result_IO_AFNS_p1 = minimize( negloglik_AFNS, p0_ind, args=(y_period1, t_period1, T_period1, "independent"), method='L-BFGS-B', options={'maxiter': 500})
end = time.time()
param_IO_AFNS_p1 = result_IO_AFNS_p1.x
param_IO_AFNS_p1 = np.array([-0.86678197, -3.20193596, -2.48403875, -1.20156467,  0.02075529,
       -0.01070146, -0.01829144, -5.66271818, -5.38420331, -4.15437525,
       -7.51905435])
a_int, P_int, A, B, H_chol, b, M, Omega = StateSpacemodel_AFNS(param_IO_AFNS_p1, t, T, "independent")
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, A, B, H_chol, b, M, Omega, a_int, P_int)
N_obs, N_mat = y.shape
yfit_IO_AFNS_p1 = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_IO_AFNS_p1[i, :] = A[:, i] + B[:, :, i] @ filtered_alpha[:, i]
rmse_IN_AFNS_p1 = np.sqrt(np.nanmean((y[0:index1,] - yfit_IO_AFNS_p1[0:index1,]) ** 2, axis=0)) * 1e4
rmse_OU_AFNS_p1 = np.sqrt(np.nanmean((y[index1:,] - yfit_IO_AFNS_p1[index1:,]) ** 2, axis=0)) * 1e4
rmse_IO_AFNS_p1 = np.sqrt(np.nanmean((y - yfit_IO_AFNS_p1) ** 2, axis=1)) * 1e4



#---------------- L-BFGS-B method----------------------
start = time.time()
result = minimize(
    negloglik_AFNS,
    p0_corr,
    args=(y, t, T, "correlated"),
    method='L-BFGS-B',
    callback=show_progress,
    options={'maxiter': 500}
)
end = time.time()
print(f"time: {(end - start) / 60:.1f} min")
print(result.message)
print("estimated param:", result.x)
param_hat_NS_corr0 = result.x
param_hat_NS_L_BFGS_B = np.array([ 3.69456250e-01,  5.47590244e-02,  4.83987354e-02, -1.60097959e+00,
        3.12947622e-01,  7.08111703e-01,  1.68578495e-01,  1.01473825e-01,
        7.60002765e-02,  2.55638181e+01, -4.18045287e-02,  3.67286307e-02,
       -9.34481485e-04, -3.98841741e+00, -1.77839975e-02, -5.78784296e+00,
       -2.20389263e-01, -1.50648571e-02, -2.61375352e+00, -7.76564424e+00])
#---------------------------------------------------------------------

#------------ Nelder-Mead method----------------------
start = time.time()
res = minimize(negloglik_AFNS, param_hat_NS_2, args=(y, t, T, "correlated"),
               method="Nelder-Mead", callback=show_progress,
               options={"maxiter": 20000, "maxfev": 20000,
                        "xatol": 1e-6, "fatol": 1e-6, "adaptive": False})
end = time.time()

print(f"time: {(end - start) / 60:.1f} min")
print(res.message)
print("estimated param:", res.x)
param_hat_NS_Nelder_Mead = res.x
param_hat_NS_Nelder_Mead = np.array([ 3.69958020e-01,  1.20307967e-01,  9.32088220e-03, -1.59816861e+00,
        3.55639427e-01,  6.96398850e-01,  1.56532470e-01,  1.03783609e-01,
        7.36529416e-02,  2.55621706e+01,  2.22130365e-02, -1.82611597e-02,
       -1.29012639e-02, -3.98907862e+00, -1.80963765e-02, -5.78786336e+00,
       -2.20309625e-01, -1.20895061e-02, -2.59943456e+00, -7.76590120e+00])
#---------------------------------------------------------------------



# now we have the callibrated estimates, now we want to plot the term structures:
a_int, P_int, A, B, H_chol, b, M, Omega = StateSpacemodel_AFNS(param_hat_NS_corr0, t, T, "correlated")
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, A, B, H_chol, b, M, Omega, a_int, P_int)


#--- plotting -----
N_obs, N_mat = y.shape
yfit_tt = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_tt[i, :] = A[:, i] + B[:, :, i] @ filtered_alpha[:, i]

col_idx = [3, 7, 9, 16]   # 1M, 1Y, 3Y, 10Y in the order of ESTRZY
labels = ['1M', '1Y', '3Y', '10Y']
#plot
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


