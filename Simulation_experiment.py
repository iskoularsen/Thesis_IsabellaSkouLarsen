import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# ----------------------------
# 1. True parameters & setup
# ----------------------------
kappa_true = 1.5      # speed of mean reversion
theta_true = 0.05     # long-run mean
sigma_true = 0.3      # vol
dt = 1/252            # e.g. daily sampling
T = 2000              # number of observations
x0 = theta_true

# ----------------------------
# 2. Exact OU simulation
# ----------------------------
def simulate_ou(kappa, theta, sigma, dt, T, x0, rng):
    X = np.empty(T + 1)
    X[0] = x0
    b = np.exp(-kappa * dt)
    var = (sigma**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * dt))
    std = np.sqrt(var)
    for t in range(T):
        mean = X[t] * b + theta * (1 - b)
        X[t + 1] = mean + std * rng.standard_normal()
    return X

X = simulate_ou(kappa_true, theta_true, sigma_true, dt, T, x0, rng)
plt.plot(X)

def neg_log_likelihood(params, X, dt):
    kappa, theta, sigma = params
    if kappa <= 0 or sigma <= 0:
        return 1e10  # keep optimizer in valid region

    b = np.exp(-kappa * dt)
    var = (sigma**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * dt))

    X_prev = X[:-1]
    X_next = X[1:]
    mean = X_prev * b + theta * (1 - b)

    resid = X_next - mean
    ll = -0.5 * np.sum(np.log(2 * np.pi * var) + resid**2 / var)
    return -ll  # negative, since we minimize

# ----------------------------
# 4. MLE on the single simulated path
# ----------------------------
x0_guess = [1.0, 0.0, 0.2]  # starting guess (kappa, theta, sigma)
res = minimize(neg_log_likelihood, x0_guess, args=(X, dt),
                method="Nelder-Mead")

kappa_hat, theta_hat, sigma_hat = res.x
print("True:      ", kappa_true, theta_true, sigma_true)
print("Estimated: ", kappa_hat, theta_hat, sigma_hat)

# ----------------------------
# 5. Tiny Monte Carlo recovery study
# ----------------------------
M = 200
estimates = np.zeros((M, 3))

for m in range(M):
    Xm = simulate_ou(kappa_true, theta_true, sigma_true, dt, T, x0, rng)
    res_m = minimize(neg_log_likelihood, x0_guess, args=(Xm, dt),
                      method="Nelder-Mead")
    estimates[m] = res_m.x

mean_est = estimates.mean(axis=0)
std_est = estimates.std(axis=0)

print("\nMonte Carlo over", M, "paths, T =", T)
print(f"{'param':>8} {'true':>8} {'mean_hat':>10} {'bias':>8} {'std_hat':>8}")
for name, true_val, m_, s_ in zip(
    ["kappa", "theta", "sigma"],
    [kappa_true, theta_true, sigma_true],
    mean_est, std_est
):
    print(f"{name:>8} {true_val:>8.3f} {m_:>10.3f} {m_-true_val:>8.3f} {s_:>8.3f}")


#trying myself
from scipy.linalg import expm

kappa_phi = 1.5096
kappa_theta = 1.3673
rho = -0.89996
sigma_phi = 4.4006*10**-3
sigma_theta = 3.3302*10**-3

A = np.array([[kappa_phi, -kappa_phi], [0, kappa_theta]])  # Example matrix
Sigma_X = np.array([[sigma_phi,0], [rho*sigma_theta, np.sqrt(1-rho**2)*sigma_theta]])  # Example Sigma matrix
exp_A = expm(-A)  # Compute the matrix exponential
print(exp_A)
from numpy import linalg as LA
eigenvalues, eigenvectors = LA.eig(A)
print( eigenvalues)

h=1.0
#trying to Determine Q(h) the integral of exp(-A*s)SigmaSigma'exp(-A'*s) from 0 to h
def compute_Q(h, A, Sigma, rtol=1e-10, atol=1e-12):
    from scipy.integrate import quad_vec
    from scipy.linalg import expm

    def integrand(s):
        exp_As = expm(-A * s)
        return exp_As @ Sigma @ Sigma.T @ exp_As.T

    Q, err = quad_vec(integrand, 0, h, epsabs=atol, epsrel=rtol)
    return Q

Q = compute_Q(h, A, Sigma, rtol=1e-10, atol=1e-12)
print("Q(h):")
print(Q)


#litteratur: https://pages.stat.wisc.edu/~bwu62/771/golub1996.pdf under problem 11.3.4
#or the orginial paper: https://www.olemartin.no/artikler/vanloan.pdf
def compute_Q(h, A, Sigma):
    """
    Q(h) = int_0^h expm(-A s) @ Sigma @ Sigma.T @ expm(-A s).T ds
    via Van Loan's block matrix exponential trick.
    """
    n = A.shape[0]
    SS = Sigma @ Sigma.T

    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = A
    M[:n, n:] = SS
    M[n:, n:] = -A.T
    M *= h

    E = expm(M)
    M12 = E[:n, n:]
    M22 = E[n:, n:]      # = expm(-A.T * h)

    return M22.T @ M12

Q_van_loan = compute_Q(h, A, Sigma)
print("Q(h) via Van Loan's method:")
print(Q_van_loan)

# ----------------------------
# True parameters & setup
# ----------------------------
kappa_phi = 1.5096
kappa_theta = 1.3673
rho = -0.89996
sigma_phi = 4.4006*10**-3
sigma_theta = 3.3302*10**-3
theta = 2.0781*10**-4
X_bar= np.array([[theta], [theta]])
K = np.array([[kappa_phi, -kappa_phi], [0, kappa_theta]])  # Example matrix
Sigma_X = np.array([[sigma_phi,0], [rho*sigma_theta, np.sqrt(1-rho**2)*sigma_theta]])
dt = 1/252            # e.g. daily sampling
T = 2000              # number of observations



# ----------------------------
# simmulating the 2D OU process
# ----------------------------
def simulate_ou_2D(kappa, theta, sigma, dt, T, x0, rng):
    X = np.zeros((2,T + 1))
    X[:,0] = X_bar[:,0]
    Lambda = expm(-K*dt)
    Q_van_loan = compute_Q(dt, K, Sigma_X)
    L = cholesky(Q_van_loan, lower=True)
    for t in range(T):
        mean = Lambda @ X[:,t] + (np.identity(2) - Lambda) @ X_bar
        X[:, t + 1] = mean + L @ rng.standard_normal(2)
    return X


