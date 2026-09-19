import numpy as np
from Helper_function import stationary_cov_2f
from Measurement_eq import computeYieldLoadings
from Transition_eq import mu_cal, Lambda_cal, Q_cal, Xbar_P_cal
import time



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
param= np.array([0.4083, -5.4323, 0.3059, 0.0002,  -5.7018, -6.1787,  10.8253, -7.5671, 0, 0])
T = matZC_Estr_cali #get from Calibration file
t = t_y #get from calibration file
t_J = t_J.to_numpy() #get from calibration file
start = time.time()
a_int, P_int, d, Z, Sigma, b, M , Omega = StateSpaceModel_3f(param, t, T, t_J)
end = time.time()
print(end-start)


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
    theta_bar = param[3]
    sigma_theta = np.exp(param[4])
    omega = np.exp(param[5]) #jumping process
    a = np.array([1, 0])  # fixed jumping process
    rho = 0.9*(1-2*np.exp(param[6])/(1+np.exp(param[6])))
    sigma = np.exp(param[7]) #std measurement error

    if len(param) == 8:
        lambda_xi = 0  # market price of risk of xi
        lambda_theta = 0  # market price of risk of theta
    else:
        lambda_xi = param[8]  # market price of risk of xi
        lambda_theta = param[9]  # market price of risk of theta

    ACT360 = 360
    indicator = np.isin(t, t_J).astype(int)
    dt = np.diff(t) / np.timedelta64(1, 'D') / ACT360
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
    #check for i=21 and j=3 that the first entery in t_J is a jumping point
    for i in range(N_obs):
        for j in range(N_mat):
            A, z = computeYieldLoadings(t[i], T.iloc[i,j], t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar)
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
        a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param, t, T, t_J)
        loglik, *_ = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int, P_int)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return 1e10   # penalize numerically broken parameter regions instead of crashing

    if not np.isfinite(loglik):
        return 1e10

    return -loglik

result = minimize(
    neg_loglik,
    param,
    args=(t, T, t_J, y),
    method='Nelder-Mead',     # derivative-free — robust to the occasional blow-up region
    options={'maxiter': 5000, 'xatol': 1e-8, 'fatol': 1e-6, 'disp': True}
)

print(result.success, result.message)
print("Final -loglik:", result.fun)
param_hat = result.x

