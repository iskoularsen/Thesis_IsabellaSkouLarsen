import numpy as np
from scipy.linalg import expm
import  pandas as pd
import os

############################################################################
#------ Calculats matrix exponentials and integral of matrix expnentials----
############################################################################

#litteratur: https://pages.stat.wisc.edu/~bwu62/771/golub1996.pdf under problem 11.3.4
#or the orginial paper: https://www.olemartin.no/artikler/vanloan.pdf
def Van_loan(h, K, Sigma):
    n = K.shape[0]
    SS = Sigma @ Sigma.T

    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = K
    M[:n, n:] = SS
    M[n:, n:] = -K.T
    M *= h

    E = expm(M)
    M12 = E[:n, n:]
    M22 = E[n:, n:]          # = expm(-K.T * h)

    A_d = M22.T               # = expm(-K * h)
    Q_d = M22.T @ M12
    Q_d = 0.5 * (Q_d + Q_d.T)  # symmetrize for numerical safety
    return A_d, Q_d

def unpack_params(params):
    kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, X_bar_1, X_bar_2 = params

    K = np.array([[kappa_xi, -kappa_xi],
                  [0.0,        kappa_theta]])

    X_bar = np.array([X_bar_1, X_bar_2])

    Sigma = np.array([[sigma_xi, 0.0],
                       [rho * sigma_theta, np.sqrt(1 - rho**2) * sigma_theta]])

    return K, X_bar, Sigma

#stationary variance of X
def stationary_cov_2f(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta):
    s22 = sigma_theta**2 / (2 * kappa_theta)
    s12 = (rho * sigma_xi * sigma_theta + kappa_xi * s22) / (kappa_xi + kappa_theta)
    s11 = s12 + sigma_xi**2 / (2 * kappa_xi)
    return np.array([[s11, s12],
                      [s12, s22]])


####### Converting back to parameters ########
def to_natural(param):
    return np.array([np.exp(param[0]), np.exp(param[1]), np.exp(param[2]), param[3]*1e-3, np.exp(param[4]),
                     np.exp(param[5]), 0.9 * (1 - 2 * np.exp(param[6]) / (1 + np.exp(param[6]))),
                     np.exp(param[7]), param[8], param[9]])

### For loading data ###
def load_inputs_csv(folder='sensitivity_inputs'):
    """Read the CSVs written by export_sensitivity_inputs.py (your Python calibration)."""
    f = lambda name: os.path.join(folder, name)
    rd = lambda name: pd.read_csv(f(name), index_col='Date', parse_dates=['Date'])

    p = pd.read_csv(f('params.csv'), index_col='name')['value']
    states = rd('states.csv')
    yields = rd('yields.csv')
    d = rd('d.csv')
    Z = np.stack([rd(f'Z_{s}.csv').to_numpy().T for s in ['xi', 'theta', 'J']
                  if os.path.exists(f(f'Z_{s}.csv'))], axis=1)       # (N_mat, N_states, N_obs)

    cal = dict(
        k_xi=p['k_xi'], k_theta=p['k_theta'], theta_bar=p['theta_bar'],
        sig_xi=p['sig_xi'], sig_theta=p['sig_theta'], rho=p['rho'],
        State=states.to_numpy().T,          # (N_states, N_obs)
        Z=Z,
        d=d.to_numpy().T,                   # (N_mat, N_obs)
        yEster=yields.to_numpy(),           # (N_obs, N_mat)
        t_y=pd.DatetimeIndex(yields.index),
        t_J=pd.DatetimeIndex(pd.read_csv(f('jump_dates.csv'), parse_dates=['Date'])['Date']),
    )
    OISZCMP1 = BCE_meetings = None
    if os.path.exists(f('ois_mp1.csv')):
        ois = pd.read_csv(f('ois_mp1.csv'), parse_dates=['Date'])
        OISZCMP1 = pd.Series(ois['mid'].to_numpy(float), index=pd.DatetimeIndex(ois['Date']))
    if os.path.exists(f('ecb_meetings.csv')):
        BCE_meetings = pd.DatetimeIndex(pd.read_csv(f('ecb_meetings.csv'), parse_dates=['Date'])['Date'])
    return OISZCMP1, BCE_meetings, cal
