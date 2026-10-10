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

def Xbar_P_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, theta_bar):
    X_bar_P2 =  theta_bar + (lambda_xi*rho*sigma_theta+lambda_theta*np.sqrt(1-rho**2)*sigma_theta)/kappa_theta
    X_bar_P1 = X_bar_P2 + sigma_xi*lambda_xi/kappa_xi
    return X_bar_P1, X_bar_P2

def mu_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, theta_bar, tau):
    X_bar_P1, X_bar_P2 = Xbar_P_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, lambda_xi, lambda_theta, theta_bar)
    exp_xi = np.exp(-kappa_xi * tau)
    exp_theta = np.exp(-kappa_theta * tau)
    mu2 = X_bar_P2*(1-exp_theta)
    mu1 = (1-exp_xi)*(X_bar_P2+sigma_xi*lambda_xi/kappa_xi) + X_bar_P2*kappa_xi*(exp_theta-exp_xi)/(kappa_theta-kappa_xi)
    return np.array([mu1,mu2])

def Lambda_cal(kappa_xi, kappa_theta, tau):
    exp_xi = np.exp(-kappa_xi * tau)
    exp_theta = np.exp(-kappa_theta * tau)
    if np.isclose(kappa_xi, kappa_theta):
        Lambda12 = kappa_xi * tau * exp_xi   # L'Hopital limit as kappa_theta -> kappa_xi
    else:
        Lambda12 = kappa_xi * (exp_theta - exp_xi) / (kappa_xi - kappa_theta)
    return np.array([[exp_xi, Lambda12],
                      [0,      exp_theta]])

def Q_cal(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, tau):
    exp_2xi = np.exp(-2 * kappa_xi * tau)  # <-- was exp(-kappa_xi*tau)
    exp_2theta = np.exp(-2 * kappa_theta * tau)
    exp_xi_theta = np.exp(-tau * (kappa_theta + kappa_xi))
    k = kappa_xi/(kappa_xi-kappa_theta)
    Q22 = sigma_theta**2*(1-exp_2theta)/(2*kappa_theta)
    Q12 = (1-exp_xi_theta)/(kappa_theta+kappa_xi)*(sigma_theta*sigma_xi*rho-sigma_theta**2*k)+(1-exp_2theta)/(2*kappa_theta)*sigma_theta**2*k
    Q11 = (1-exp_2xi)/(2*kappa_xi)*(sigma_xi**2-2*sigma_theta*sigma_xi*rho*k+sigma_theta**2*k**2) + (1-exp_xi_theta)/(kappa_theta+kappa_xi)*(2*sigma_theta*sigma_xi*rho*k-2*sigma_theta**2*k**2) + (1-exp_2theta)/(2*kappa_theta)*sigma_theta**2*k**2
    return np.array([[Q11, Q12],
                      [Q12,      Q22]])


#### NOT USED ##########
#using matrix multiplication slower runtime
########################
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



