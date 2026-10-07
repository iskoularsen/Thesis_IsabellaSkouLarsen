import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from StateSpaceModel_3F import StateSpaceModel_3f, kalman_filter_loglik, neg_loglik


###### USER INPUT #######
#Uses your own functions: StateSpaceModel_3f, kalman_filter_loglik, neg_loglik
#t   : observation dates (np.datetime64 array), same as in calibration
#T   : (N_obs x N_mat) DataFrame of maturity dates, ON ... 10Y, same as in calibration
#t_J : ECB jump dates (np.datetime64 array), same as in calibration (must lie in t)
#########################

labels = ['ON', '2D', '1W', '1M', '3M', '6M', '9M', '1Y', '2Y', '3Y',
          '4Y', '5Y', '6Y', '7Y', '8Y', '9Y', '10Y']


####### True parameters (Table 1, whole sample) in the raw/unconstrained form #######
def make_raw_param(kappa_xi, sigma_xi, kappa_theta, theta_bar, sigma_theta, omega, rho, sigma, lambda_xi, lambda_theta):
    #inverse of rho = 0.9*(1-2*exp(x)/(1+exp(x)))
    p = (1 - rho / 0.9) / 2
    x_rho = np.log(p / (1 - p))
    return np.array([np.log(kappa_xi), np.log(sigma_xi), np.log(kappa_theta), theta_bar,
                     np.log(sigma_theta), np.log(omega), x_rho, np.log(sigma),
                     lambda_xi, lambda_theta])

param_true = make_raw_param(kappa_xi=1.5042, sigma_xi=0.0043731, kappa_theta=1.3578, theta_bar=0.00020136,
                            sigma_theta=0.0033399, omega=0.0020732, rho=-0.85, sigma=0.00051719,
                            lambda_xi=0.00023246, lambda_theta=-0.00016896)


####### Simulation under P #######
def simulate_yields_P(param, t, T, t_J, seed=None, r0=None):
    rng = np.random.default_rng(seed)
    N_obs = T.shape[0] #number of observations
    N_mat = T.shape[1] #number of maturities
    N_states = 3 #number of latent states
    sigma = np.exp(param[7]) #std measurement error

    #d, Z: Q-pricing loadings | b, M, Omega: P-transition | a_int, P_int: initial distribution
    a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param, t, T, t_J)

    alpha_true = np.full((N_obs, N_states), np.nan)
    y_sim = np.full((N_obs, N_mat), np.nan)

    #initial state: alpha_0 ~ N(a_int, P_int), same prior as the filter
    alpha = rng.multivariate_normal(a_int, P_int)

    for i in range(N_obs):
        alpha_true[i, :] = alpha

        #measurement equation: y_i = d_i + Z_i alpha_i + sigma * e_i
        e = rng.standard_normal(N_mat)
        y_sim[i, :] = d[:, i] + Z[:, :, i] @ alpha + sigma * e

        #transition equation under P: alpha_{i+1} = M_i alpha_i + b_i + Omega_i eta_i
        eta = rng.standard_normal(N_states)
        alpha = M[:, :, i] @ alpha + b[:, i] + Omega[:, :, i] @ eta

    y_sim = pd.DataFrame(y_sim, index=pd.to_datetime(t), columns=labels[:N_mat])
    alpha_true = pd.DataFrame(alpha_true, index=pd.to_datetime(t), columns=['xi', 'theta', 'r'])
    return y_sim, alpha_true


y_sim, alpha_true = simulate_yields_P(param_true, t, T, t_J, seed=1)
y = y_sim.to_numpy() #(N_obs, N_mat), same format as yEster_cali.to_numpy()


####### Plot simulated yields and states #######
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for lab in ['ON', '1Y', '5Y', '10Y']:
    ax[0].plot(y_sim.index, 100 * y_sim[lab], label=lab)
ax[0].set_title('Simulated eSTR yields under P')
ax[0].set_ylabel('%')
ax[0].legend()
for col in alpha_true.columns:
    ax[1].plot(alpha_true.index, 100 * alpha_true[col], label=col)
ax[1].set_title('True simulated states')
ax[1].legend()
plt.tight_layout()
plt.show()


####### Check 1 (cheap): filter at the TRUE parameters should track the true states #######
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_true, t, T, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int, P_int)
#if your filter returns (N_states, N_obs), transpose it
fa = filtered_alpha if filtered_alpha.shape[0] == y.shape[0] else filtered_alpha.T

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for k, name in enumerate(['xi', 'theta', 'r']):
    ax[k].plot(alpha_true.index, alpha_true[name], label='true')
    ax[k].plot(alpha_true.index, fa[:, k], '--', label='filtered')
    ax[k].set_title(name)
    ax[k].legend()
plt.tight_layout()
plt.show()
print('RMSE innovations (bp):', 1e4 * np.sqrt(np.nanmean(innovations ** 2)), ' true sigma (bp):', 1e4 * np.exp(param_true[7]))


####### Check 2: calibrate on simulated data and compare with the truth #######
def to_natural(param):
    return np.array([np.exp(param[0]), np.exp(param[1]), np.exp(param[2]), param[3], np.exp(param[4]),
                     np.exp(param[5]), 0.9 * (1 - 2 * np.exp(param[6]) / (1 + np.exp(param[6]))),
                     np.exp(param[7]), param[8], param[9]])

names = ['kappa_xi', 'sigma_xi', 'kappa_theta', 'theta_bar', 'sigma_theta', 'omega', 'rho', 'sigma', 'lambda_xi', 'lambda_theta']

param0 = param_true + 0.2 * np.random.default_rng(0).standard_normal(len(param_true)) #perturbed start
result_sim = minimize(neg_loglik, param0, args=(t, T, t_J, y), method='Nelder-Mead',
                      options={'maxiter': 2000, 'xatol': 1e-6, 'fatol': 1e-6, 'disp': True})

comparison = pd.DataFrame({'true': to_natural(param_true), 'start': to_natural(param0),
                           'estimated': to_natural(result_sim.x)}, index=names)
print(comparison)
print('neg loglik at truth:', neg_loglik(param_true, t, T, t_J, y), ' at estimate:', result_sim.fun)


####### Optional: Monte Carlo over several seeds (slow: one calibration per seed) #######
# n_sim = 10
# estimates = []
# for s in range(n_sim):
#     y_s, _ = simulate_yields_P(param_true, t, T, t_J, seed=100 + s)
#     res = minimize(neg_loglik, param_true, args=(t, T, t_J, y_s.to_numpy()), method='Nelder-Mead',
#                    options={'maxiter': 2000, 'disp': False})
#     estimates.append(to_natural(res.x))
# estimates = pd.DataFrame(estimates, columns=names)
# print(pd.DataFrame({'true': to_natural(param_true), 'mean': estimates.mean(), 'std': estimates.std()}))