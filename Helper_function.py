import numpy as np
from scipy.linalg import expm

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
    #Q_d = 0.5 * (Q_d + Q_d.T)  # symmetrize for numerical safety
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