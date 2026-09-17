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
from scipy.linalg import expm, cholesky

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
def compute_Q_OLD(h, A, Sigma, rtol=1e-10, atol=1e-12):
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
def compute_Q(h, K, Sigma):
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

Q_van_loan = compute_Q(h, H, Sigma)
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
X_bar = np.array([theta, theta])
K = np.array([[kappa_phi, -kappa_phi], [0, kappa_theta]])  # Example matrix
Sigma_X = Sigma=  np.array([[sigma_phi,0], [rho*sigma_theta, np.sqrt(1-rho**2)*sigma_theta]])
dt = 1/252            # e.g. daily sampling
T = 2000             # Maturity (in observations?)



# ----------------------------
# simmulating the 2D OU process
# ----------------------------
def simulate_ou_2D(X_bar, K, Sigma_X, dt, T, rng):
    #dX_t = K (X_bar - X_t) dt + Sigma dW_t
    X = np.zeros((2,T + 1))
    X[:,0] = X_bar
    Lambda, Q_d = compute_Q(dt, K, Sigma_X)
    L = cholesky(Q_d, lower=True)

    I = np.identity(2)
    for t in range(T):
        mean = Lambda @ X[:, t] + (I - Lambda) @ X_bar
        X[:, t + 1] = mean + L @ rng.standard_normal(2)

    return X

X = simulate_ou_2D(X_bar, K, Sigma_X, dt, T, rng)

plt.plot(X[0,:], label='phi')
plt.plot(X[1,:], label='theta')
plt.legend()

## log likelihood function for 2D OU process
def unpack_params(params):
    kappa_phi, kappa_theta, rho, sigma_phi, sigma_theta, theta = params

    K = np.array([[kappa_phi, -kappa_phi],
                  [0.0,        kappa_theta]])

    X_bar = np.array([theta, theta])

    Sigma = np.array([[sigma_phi, 0.0],
                       [rho * sigma_theta, np.sqrt(1 - rho**2) * sigma_theta]])

    return K, X_bar, Sigma

def neg_log_likelihood_2D(params, X, dt):
    K, X_bar, Sigma = unpack_params(params)
    Lambda, Q_d = compute_Q(dt, K, Sigma)

    T = X.shape[1] - 1
    ll = 0.0
    I = np.identity(2)

    for t in range(T):
        mean = Lambda @ X[:, t] + (I - Lambda) @ X_bar
        resid = X[:, t + 1] - mean
        ll += -0.5 * (np.log(np.linalg.det(Q_d)) + resid.T @ np.linalg.inv(Q_d) @ resid)

    return -ll

kappa_phi = 1.5096
kappa_theta = 1.3673
rho = -0.89996
sigma_phi = 4.4006*10**-3
sigma_theta = 3.3302*10**-3
theta = 2.0781*10**-4

init_params = np.array([1.2096, 1.0673, -0.89996, 4.4006*10**-3, 3.3302*10**-3, 2.0781*10**-4])
from scipy.optimize import minimize
res = minimize(neg_log_likelihood_2D, init_params, args=(X, dt),
               method="Nelder-Mead",
               options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10})

kappa_phi_hat, kappa_theta_hat, rho_hat, sigma_phi_hat, sigma_theta_hat, theta_hat = res.x

print("True: ", kappa_phi, kappa_theta, rho, sigma_phi, sigma_theta, theta)
print("Hat:  ", kappa_phi_hat, kappa_theta_hat, rho_hat, sigma_phi_hat, sigma_theta_hat, theta_hat)
print("converged:", res.success)


# ----------------------------
# simmulating the jumping process
# ----------------------------

#True prameters for the jump process
a = np.array([1, 0]) #fixed
w = 2.0674 * 10**-3
r0 = 0.05

#Jump index assume 8 metting per yer
def Jump_index(T, meetings_per_year=8, Year_in_days=252):
    step = Year_in_days/meetings_per_year
    jump_index = np.arange(0, T, step).astype(int)
    return jump_index

jump_index = Jump_index(T, meetings_per_year=8, Year_in_days=252)

def simulate_jump_process(X, a, w, r0, jump_index, rng):
    X = X.copy()
    Tn = X.shape[1] -1
    r = np.empty(Tn + 1)
    r[0]=r0
    for t in range(Tn):
        r[t + 1] = r[t]
        if t in jump_index[1:]:  # jump happens AT index t
            J = a.T @ X[:, t] + w * rng.standard_normal()  # uses X_t, not X_{t+1}
            r[t + 1] += J
    return r

J_t = simulate_jump_process(X, a, w, r0, jump_index, rng)
plt.plot(J_t)

jump_idx_arr = np.array(sorted(jump_index))
J_obs = J_t[jump_idx_arr + 1] - J_t[jump_idx_arr]     # realized jump sizes
xi_at_jumps = X[0, jump_idx_arr]                   # xi_t used to build each jump

resid = J_obs[1:] - w * xi_at_jumps[1:]
w_hat = np.sqrt(np.mean(resid**2))   # MLE (ML uses 1/n, not 1/(n-1))

print("True w:", w)
print("Hat  w:", w_hat)

#montecarlo study for the jump process
def run_one_trial(X_bar, K, Sigma_X, dt, T, jump_index, a, w_true, r0, rng):
    """Simulate one path of (xi,theta) and r, then return the MLE of w,
    matching the convention that r does not jump at jump_index[0]."""
    X = simulate_ou_2D(X_bar, K, Sigma_X, dt, T, rng)
    r = simulate_jump_process(X, a, w_true, r0, jump_index, rng)

    jump_idx_arr = np.array(sorted(jump_index))
    J_obs = r[jump_idx_arr + 1] - r[jump_idx_arr]
    xi_at_jumps = X[0, jump_idx_arr]

    # drop the first entry (index 0), since no jump occurs there
    resid = J_obs[1:] - a[0] * xi_at_jumps[1:]
    w_hat = np.sqrt(np.mean(resid**2))
    return w_hat

n_mc = 2000
w_true = 2.0674 * 10**-3
a = np.array([1.0, 0.0])   # gamma fixed = 1, matching a' = (gamma, 0)

jump_index = Jump_index(T, meetings_per_year=8, Year_in_days=252)
n_jumps = len(jump_index) - 1   # exclude index 0 — one fewer usable jump

w_hats = np.empty(n_mc)
master_rng = np.random.default_rng(12345)

for m in range(n_mc):
    trial_rng = np.random.default_rng(master_rng.integers(1e9))
    w_hats[m] = run_one_trial(X_bar, K, Sigma_X, dt, T, jump_index,
                               a, w_true, r0=0.0, rng=trial_rng)

mc_mean = w_hats.mean()
mc_var  = w_hats.var(ddof=1)
mc_std  = w_hats.std(ddof=1)

asymptotic_var = w_true**2 / (2 * n_jumps)
asymptotic_std = np.sqrt(asymptotic_var)

print(f"Number of usable jump dates per path: {n_jumps}")
print(f"True w:                 {w_true:.8f}")
print(f"MC mean of w_hat:        {mc_mean:.8f}")
print(f"MC bias:                 {mc_mean - w_true:.3e}")
print(f"MC variance of w_hat:    {mc_var:.4e}")
print(f"Asymptotic variance:     {asymptotic_var:.4e}")
print(f"MC std of w_hat:         {mc_std:.4e}")
print(f"Asymptotic std:          {asymptotic_std:.4e}")