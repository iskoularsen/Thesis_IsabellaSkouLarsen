import numpy as np
import time
from Helper_function import Van_loan, unpack_params
from Measurement_eq import computeYieldLoadings
from Transition_eq import Compute_transition_loading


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

def StateSpaceModel_3f(param, t, T, t_J):
    N_obs =  T.shape[0] #number of observations
    N_mat = T.shape[1] #number of maturities
    N_states = 3 #Number of latent states
    g = N_mat + N_states #numbers of errors

    #initializing the loadings
    #measurement matrices
    d = np.full((N_mat, N_obs), np.nan)
    Z = np.full((N_mat, N_states, N_obs), np.nan)
    Sigma = np.full((N_mat, N_mat + 3, N_obs), np.nan)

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
        gamma_J = 0
    else:
        lambda_xi = param[8]  # market price of risk of xi
        lambda_theta = param[9]  # market price of risk of theta

    ACT360 = 360
    indicator = np.isin(t, t_J).astype(int)
    dt = np.diff(t) / np.timedelta64(1, 'D') / ACT360
    dt = np.append(dt, dt[-1])

    #Constant entries for Measurement matrix
    Sigma[:,:N_mat,:]= sigma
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
            A, z = computeYieldLoadings(t[i], T.iloc[i,j], t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar, theta_bar)
            Z[j,:,i] = np.append(z, 1)
            d[j,i] = A
        mu, Lambda, h, Q = Compute_transition_loading(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta,lambda_xi, lambda_theta, theta_bar, theta_bar, dt[i])
        M[0:2,0:2,i] = Lambda
        b[0:2,i] = mu
        Omega[0:2,0:2,i] = h




