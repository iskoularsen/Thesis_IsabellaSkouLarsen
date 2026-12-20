import numpy as np
import time
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns


###### impoprting policy rates to create figures ####
Policy_rates= pd.read_excel("data.xlsx", sheet_name="Policy_rates")


#plotting
date_col = Policy_rates.columns[0]
Policy_rates[date_col] = pd.to_datetime(Policy_rates[date_col])
Policy_rates = Policy_rates.sort_values(date_col).set_index(date_col)

cutoff = pd.Timestamp("2008-10-15")

Policy_rates["Policy_rate"] = np.where(
    Policy_rates.index < cutoff,
    Policy_rates["MRO"],
    Policy_rates["DFR"]
)

Policy_rates["diff"] = Policy_rates["Policy_rate"]- Policy_rates["ESTR_FULL"]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(Policy_rates.index, Policy_rates["diff"],
        label="policy rate - ESTR ", color="black", linewidth=1.2)
ax.plot(dates, filtered_alpha[3, :]*100, color=colors[0], linewidth=1,  label="s")
ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
ax.set_xlabel("")
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="upper right")

ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
#plt.savefig("policy_rates.pdf", bbox_inches="tight")   # vector PDF for LaTeX
plt.show()


#data from calibration
T = matZC_Estr_cali_np
t = t_y_np
t_J = t_J_np
y = yEster_cali.to_numpy()
N_PARAM_3F = 10
breaks = np.array(["2015-06-30"], dtype="datetime64[ns]")
regime = np.searchsorted(breaks, t, side="right")

#calibrated parameters from the 3F model
param_hat_whole = np.array([-0.80611067 ,-6.17217923 , 0.45352228 , 0.46072414, -4.77453381, -6.31261198,
 10.82185984, -7.48965285 , 0.08507652 ,-0.35124194])

param = np.append(param_hat_whole, [3.688,-10, -10])
#defining the statespace
def StateSpaceModel_4f(param, t, T, t_J, regime, n3=N_PARAM_3F):
    a3, P3, d, Z3, Sigma, b3, M3, Om3 = StateSpaceModel_3f(param[:n3], t, T, t_J)
    kappa_s = np.exp(param[n3])                 # > 0
    sig_t   = np.exp(param[n3 + 1:])[regime]    # sigma_k(t_i),

    nobs, N = T.shape
    yr  = np.timedelta64(365, "D")
    tau = (T - t[:, None]) / yr                 # (nobs, N), same clock as 3F
    Bs  = (1 - np.exp(-kappa_s * tau)) / kappa_s
    Cs  = sig_t[:, None]**2 / (2 * kappa_s**2) * (
          tau - 2 * Bs + (1 - np.exp(-2 * kappa_s * tau)) / (2 * kappa_s))

    # measurement: add column for s, convexity into intercept
    Z = np.zeros((N, 4, nobs))
    Z[:, :3, :] = Z3
    Z[:, 3, :] = (Bs / tau).T
    d = d - (Cs / tau).T

    # transition
    dt  = np.diff(t) / yr
    dt = np.append(dt, dt[-1])
    phi = np.exp(-kappa_s * dt)
    M  = np.zeros((4, 4, nobs))
    M[:3, :3, :] = M3
    M[3, 3, :] = phi
    b  = np.vstack([b3, np.zeros(nobs)])
    Om = np.zeros((4, 4, nobs))
    Om[:3, :3, :] = Om3
    Om[3, 3, :] = sig_t * np.sqrt((1 - phi ** 2) / (2 * kappa_s))
    #added
    #jump = (M3[2, 0, :] != 0)  # same transitions where r can jump
    #Om[3, 3, jump] = 0.0  # no s-shock on those transitions

    a = np.append(a3, 0.0)
    P = np.zeros((4, 4))
    P[:3, :3] = P3
    P[3, 3] = sig_t[0]**2 / (2 * kappa_s)
    return a, P, d, Z, Sigma, b, M, Om

def neg_loglik_4F(param, t, T, t_J, y, regime, n3=N_PARAM_3F):
    try:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_4f(param, t, T, t_J, regime, n3=N_PARAM_3F)
            loglik, *_ = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int, P_int)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError, OverflowError):
        return 1e10
    if not np.isfinite(loglik):
        return 1e10
    return -loglik

#####################################################
#################### CALIBRATION ####################
#####################################################
# full estimation
param0 = np.append(param_hat_whole, [3.688, -4.6, -6.2])
bounds = [(None, None)] * N_PARAM_3F + [(np.log(8), np.log(180)), (-9, -2), (-9, -2)]

start = time.time()
res_4F = minimize(neg_loglik_4F, param0, args=(t, T, t_J, y, regime),
                  method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
print(time.time() - start, res_4F.fun, res_4F.message)
Param_4F = res_4F.x

### look at the fit
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_4f(Param_4F, t, T, t_J, regime, n3=N_PARAM_3F)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,P_int)
N_obs, N_mat = y.shape
yfit_tt = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_tt[i, :] = d[:, i] + Z[:, :, i] @ filtered_alpha[:, i]
#RMSE
rmse_whole_4F = np.sqrt(np.nanmean((y - yfit_tt) ** 2, axis=0)) * 1e4

#plot the fittet values agains the observed values
sns.set_style("whitegrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())
col_idx = [0, 16]      # ON, 10Y
labels = ["ON", "10Y"]
fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
for ax, j, lab in zip(axes, col_idx, labels):
    ax.plot(dates, y[:, j], color=colors[3], linewidth=1, label=r"$y_t$")
    ax.plot(dates, yfit_tt[:, j], color=colors[0], linewidth=1, label=r"$\hat{y}_{t|t}$")
    ax.text(0.01, 0.92, lab, transform=ax.transAxes,
            fontsize=13, va="top", ha="left")

axes[0].legend(loc="upper right", fontsize=12, frameon=False)
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.subplots_adjust(hspace=0.08)
plt.show()

#plotting the trajectory of the states
sns.set_style("whitegrid")
colors = sns.color_palette()
dates = t.ravel()

fig, axes = plt.subplots(3, 1, figsize=(14, 5), sharex=True)
axes[0].plot(dates[:],  filtered_alpha[0, :], color=colors[0], linewidth=1, label=r"$\xi_t$")
axes[0].plot(dates[:], filtered_alpha[1, :], color=colors[3], linewidth=1, label=r"$\theta_t$")
axes[0].legend(loc="upper left", fontsize=12, frameon=False)
axes[1].plot(dates[:], filtered_alpha[2, :], color=colors[0], linewidth=1)
axes[1].text(0.01, 0.92, r"$r_t$", transform=axes[1].transAxes,fontsize=13, va="top", ha="left")
axes[2].plot(dates[:], filtered_alpha[3, :], color=colors[0], linewidth=1)
axes[2].text(0.01, 0.92, r"$s_t$", transform=axes[2].transAxes,fontsize=13, va="top", ha="left")
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.subplots_adjust(hspace=0.08)
plt.show()

import matplotlib.dates as mdates

sns.set_style("whitegrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())

fig, ax = plt.subplots(figsize=(14, 3))
ax.plot(dates, filtered_alpha[3, :], color=colors[0], linewidth=1)
ax.text(0.01, 0.92, r"$s_t$", transform=ax.transAxes, fontsize=13, va="top", ha="left")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(dates[0], dates[-1])
plt.tight_layout()
plt.show()


# filtered s agains the "emperical s"
sns.set_style("whitegrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())

fig, ax = plt.subplots(figsize=(14, 3))
ax.plot(Policy_rates.index, -100*Policy_rates["diff"], label="ESTR - Policy rate", color=colors[3], linewidth=1.2)
ax.plot(dates, filtered_alpha[3, :]*10000, color=colors[0], linewidth=1,  label=r"$s_t$")
ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
ax.set_xlabel("")
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
#plt.savefig("policy_rates.pdf", bbox_inches="tight")   # vector PDF for LaTeX
plt.show()

######## now we try with a fixed mean reversion parameter #######
kappa_fix = np.log(np.log(2) / (4 / 365))      # log kappa_s, half-life 4 days
def neg_loglik_4F_fixk(p, t, T, t_J, y, regime):
    return neg_loglik_4F(np.insert(p, N_PARAM_3F, kappa_fix), t, T, t_J, y, regime)

p0 = np.append(param_hat_whole, [-4.6, -6.2])
bounds = [(None, None)] * N_PARAM_3F + [(-9, -2), (-9, -2)]

start = time.time()
res_fix = minimize(neg_loglik_4F_fixk, p0, args=(t, T, t_J, y, regime),
                   method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
end = time.time()
print((end-start)/60)
param_4F_fix = res_fix.x
param_4F_fix = np.array([-0.83831685, -6.17387764,  0.26117469,  0.47162345, -5.20916029,
       -6.26878132, 10.82161572, -7.7048041 ,  0.08614227, -0.34450037,
       -4.06781792, -4.86889191])

##### getting standard errors ########
import numdifftools as nd
N3 = N_PARAM_3F
args = (t, T, t_J, y, regime)
p_hat = param_4F_fix.copy()
free = [i for i in range(len(p_hat)) if i != 6]

def to_natural_4F(p):
    return np.concatenate([to_natural(p[:N3]), np.exp(p[N3:])])

def dnatural_4F(p):
    s = np.exp(p[6]) / (1 + np.exp(p[6]))
    d3 = np.array([np.exp(p[0]), np.exp(p[1]), np.exp(p[2]), 1e-3, np.exp(p[4]),
                   np.exp(p[5]), -1.8 * s * (1 - s), np.exp(p[7]), 1.0, 1.0])
    return np.concatenate([d3, np.exp(p[N3:])])

def f_free(q):
    p = p_hat.copy(); p[free] = q
    return neg_loglik_4F_fixk(p, *args)

q_hat = p_hat[free]
step = 1e-4 * np.maximum(np.abs(q_hat), 1e-2)
H = nd.Hessian(f_free, step=step)(q_hat)
print("eigenvalues:", np.linalg.eigvalsh(H))

cov_raw = np.linalg.inv(H)
se_raw = np.sqrt(np.diag(cov_raw))

# delta method
nat_hat = to_natural_4F(p_hat)
se_nat = np.abs(dnatural_4F(p_hat)[free]) * se_raw

# 95% CI in raw space, endpoints transformed
p_lo, p_hi = p_hat.copy(), p_hat.copy()
p_lo[free], p_hi[free] = q_hat - 1.96 * se_raw, q_hat + 1.96 * se_raw
ci_lo, ci_hi = to_natural_4F(p_lo)[free], to_natural_4F(p_hi)[free]

names = ["kappa_xi", "sigma_xi", "kappa_theta", "theta_bar", "sigma_theta", "omega",
         "rho", "sigma", "lambda_xi", "lambda_theta", "sigma_s_1", "sigma_s_2"]
tab = pd.DataFrame({"estimate": nat_hat[free], "se": se_nat,
                    "ci_low": ci_lo, "ci_high": ci_hi}, index=[names[i] for i in free])
print(tab)
print("kappa_s fixed at", np.exp(kappa_fix), "(half-life 4 days)")



a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_4f(np.insert(param_4F_fix, N_PARAM_3F, kappa_fix), t, T, t_J, regime, n3=N_PARAM_3F)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int,P_int)
N_obs, N_mat = y.shape
yfit_tt = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_tt[i, :] = d[:, i] + Z[:, :, i] @ filtered_alpha[:, i]
#RMSE
rmse_whole_4F_fix = np.sqrt(np.nanmean((y - yfit_tt) ** 2, axis=0)) * 1e4
v = innovations.T
assert v.shape == y.shape
burn = 1
rmse_tt1_4F = np.sqrt(np.nanmean(v[burn:] ** 2, axis=0)) * 1e4

residual_1y = y[:,7]-yfit_tt[:,7]
residual_2y = y[:,8]-yfit_tt[:,8]
residual_3y = y[:,9]-yfit_tt[:,9]

sns.set_style("whitegrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())

fig, ax = plt.subplots(figsize=(14, 3))
ax.plot(dates, residual_3y, color=colors[0], linewidth=1)
ax.text(0.01, 0.92, r"$s_t$", transform=ax.transAxes, fontsize=13, va="top", ha="left")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(dates[0], dates[-1])
plt.tight_layout()
plt.show()


# filtered s agains the "emperical s"
s_4F = filtered_alpha[3, :]*10000
r_4F =filtered_alpha[2, :]
sns.set_style("whitegrid")
colors = sns.color_palette()
dates = pd.to_datetime(t.ravel())

fig, ax = plt.subplots(figsize=(14, 3))
ax.plot(Policy_rates.index, -100*Policy_rates["diff"], label="ESTR - Policy rate", color=colors[3], linewidth=1.2)
ax.plot(dates, filtered_alpha[3, :]*10000, color=colors[0], linewidth=1,  label=r"$s_t$")
ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
ax.set_xlabel("")
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()



############ only period 2 #############
dates = pd.DatetimeIndex(pd.to_datetime(t))
index1 = dates.searchsorted("2020-10-03")
t_period2 = t[index1:]
regime_2  = np.zeros(len(t_period2), dtype=int)

#from 3F model
param_period2= np.array([ 3.33181423e-01, -5.60983917e+00,  3.08055740e-01,  1.97729313e-01,
       -5.85408740e+00, -6.85021571e+00,  1.08251439e+01, -7.79659023e+00,
        5.97176572e-02, -2.41018702e-03])

T_period2 = T[index1:,]
t_period2 = t[index1:]
y_period2 = y[index1:,]
p1 = np.append(param_period2, [-6])
bounds = [(None, None)] * N_PARAM_3F + [(-9, -2)]
start = time.time()
res_fix_period2 = minimize(neg_loglik_4F_fixk, p1, args=(t_period2, T_period2, t_J, y_period2, regime_2),
                   method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
end = time.time()
print((end-start)/60)
param_fix_period2 = res_fix_period2.x
param_fix_period2 = np.array([ 3.20869030e-01, -5.60199144e+00,  2.95913767e-01,  2.05841494e-01,
       -5.88221544e+00, -6.74838452e+00,  1.08253875e+01, -7.94745330e+00,
        1.05043866e-01, -6.58848069e-03, -5.07054760e+00])
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_4f(np.insert(param_fix_period2, N_PARAM_3F, kappa_fix), t_period2, T_period2, t_J, regime_2, n3=N_PARAM_3F)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y_period2, d, Z, Sigma, b, M, Omega, a_int,P_int)
N_obs, N_mat = y_period2.shape
yfit_tt_period2 = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_tt_period2[i, :] = d[:, i] + Z[:, :, i] @ filtered_alpha[:, i]
#RMSE
rmse_whole_4F_fix_period2 = np.sqrt(np.nanmean((y_period2 - yfit_tt_period2) ** 2, axis=0)) * 1e4
v = innovations.T
burn = 1
rmse_tt1_4F_period2 = np.sqrt(np.nanmean(v[burn:] ** 2, axis=0)) * 1e4



################################################
################# NOT USED #####################
################################################
##### we try again with another specification
def Bs_tilde_loading(kappa_s, t, T, t_J, delta=1/365):
    tt  = np.asarray(t).ravel()
    yr  = np.timedelta64(365, "D")
    tau = (T - tt[:, None]) / yr                         # (nobs, N)
    B   = (1 - np.exp(-kappa_s * tau)) / kappa_s
    red = np.zeros_like(tau)
    for TJ in np.asarray(t_J, dtype="datetime64[ns]"):
        x = ((TJ - tt) / yr)[:, None]                    # time to this jump day
        inwin = (x >= 0) & (x < tau)                     # jump day inside [t, T)
        cut = np.exp(-kappa_s * x) * (1 - np.exp(-kappa_s * np.minimum(delta, tau - x))) / kappa_s
        red += np.where(inwin, cut, 0.0)
    return (B - red) / tau                               # loading on s, (nobs, N)

Bs_til = Bs_tilde_loading(np.exp(kappa_fix), t, T, t_J)


def StateSpaceModel_4f_new(param, t, T, t_J, regime, Bs_til, n3=N_PARAM_3F):
    a3, P3, d, Z3, Sigma, b3, M3, Om3 = StateSpaceModel_3f(param[:n3], t, T, t_J)
    kappa_s = np.exp(param[n3])                 # > 0
    sig_t   = np.exp(param[n3 + 1:])[regime]    # sigma_k(t_i),

    nobs, N = T.shape
    yr  = np.timedelta64(365, "D")
    tau = (T - t[:, None]) / yr                 # (nobs, N), same clock as 3F
    Bs  = (1 - np.exp(-kappa_s * tau)) / kappa_s
    Cs  = sig_t[:, None]**2 / (2 * kappa_s**2) * (
          tau - 2 * Bs + (1 - np.exp(-2 * kappa_s * tau)) / (2 * kappa_s))

    # measurement: add column for s, convexity into intercept
    Z = np.zeros((N, 4, nobs))
    Z[:, :3, :] = Z3
    Z[:, 3, :] = Bs_til.T
    d = d - (Cs / tau).T

    # transition
    dt  = np.diff(t) / yr
    dt = np.append(dt, dt[-1])
    phi = np.exp(-kappa_s * dt)
    M  = np.zeros((4, 4, nobs))
    M[:3, :3, :] = M3
    M[3, 3, :] = phi
    b  = np.vstack([b3, np.zeros(nobs)])
    Om = np.zeros((4, 4, nobs))
    Om[:3, :3, :] = Om3
    Om[3, 3, :] = sig_t * np.sqrt((1 - phi ** 2) / (2 * kappa_s))
    #added
    jump = (M3[2, 0, :] != 0)  # same transitions where r can jump
    Om[3, 3, jump] = 0.0  # no s-shock on those transitions

    a = np.append(a3, 0.0)
    P = np.zeros((4, 4))
    P[:3, :3] = P3
    P[3, 3] = sig_t[0]**2 / (2 * kappa_s)
    return a, P, d, Z, Sigma, b, M, Om
def neg_loglik_4F_new(param, t, T, t_J, y, regime, Bs_til, n3=N_PARAM_3F):
    try:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_4f_new(param, t, T, t_J, regime,Bs_til, n3=N_PARAM_3F)
            loglik, *_ = kalman_filter_loglik(y, d, Z, Sigma, b, M, Omega, a_int, P_int)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError, OverflowError):
        return 1e10
    if not np.isfinite(loglik):
        return 1e10
    return -loglik
kappa_fix = np.log(np.log(2) / (4 / 365))      # log kappa_s, half-life 4 days
def neg_loglik_4F_fixk_new(p, t, T, t_J, y, regime, Bs_til):
    return neg_loglik_4F_new(np.insert(p, N_PARAM_3F, kappa_fix), t, T, t_J, y, regime,Bs_til)

#test
tt = np.asarray(t).ravel()
on_jump = np.isin(tt, np.asarray(t_J, dtype=tt.dtype))
print(Bs_til[on_jump, 0].max(), Bs_til[~on_jump, 0].min())

start = time.time()
res_fix = minimize(neg_loglik_4F_fixk_new, p0, args=(t, T, t_J, y, regime,Bs_til ),
                   method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
end = time.time()
print((end-start)/60)