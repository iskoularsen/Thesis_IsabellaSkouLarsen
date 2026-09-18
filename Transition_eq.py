import numpy as np
from numpy.linalg.linalg import cholesky

from Helper_function import Van_loan, unpack_params

#----- Estimated parameters -----
kappa_xi= 1.5096
kappa_theta = 1.3673
rho = -0.89996
sigma_xi = 4.4006*10**-3
sigma_theta = 3.3302*10**-3
theta = 2.0781*10**-4
omega = 2.0674*10**-3
lambda_xi = 0.00011
lambda_theta = -8.9453*10**-6
sigma = 4.0352*10**-4
X_bar_1 = X_bar_2 = theta #under Q
a = np.array([1, 0]) #fixed

#-----arbitrary values for tau and u1,u2-----
tau = 0.5
u1 = 1
u2 = 1

# ------- UNDER P-MEASURE ------
#alpha_i+1= b_i + M_i * alpha_i + Omega_i * Varepsilon_i
#b_i, M_i, Omega_i are defined by the solution to the riccati equations in proposition 1
#see notes for more details

def unpack_params_P(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, X_bar_1, X_bar_2):
    Lambda = np.array([lambda_xi, lambda_theta])
    K, X_bar, Sigma = unpack_params((kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, X_bar_1, X_bar_2))
    K_inv = np.linalg.inv(K)
    X_bar_P = X_bar +K_inv @ Sigma @ Lambda
    return K, X_bar_P, Sigma

def Compute_transition_loading(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta,lambda_xi, lambda_theta, X_bar_1, X_bar_2, tau):
    K, X_bar_P, Sigma = unpack_params_P(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, X_bar_1, X_bar_2)
    Lambda, Q = Van_loan(tau, K, Sigma) #tau is the time step between t and t+tau
    mu = (np.identity(2) - Lambda) @ X_bar_P
    h = np.linalg.cholesky(Q)
    return mu, Lambda, h, Q