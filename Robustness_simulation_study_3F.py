import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from StateSpaceModel_3F import StateSpaceModel_3f, neg_loglik
import time
import scipy
from joblib import Parallel, delayed
import os

###### USER INPUT #######
#Uses functions: StateSpaceModel_3f, kalman_filter_loglik, neg_loglik
#t = t_y_np      : observation dates (np.datetime64 array), same as in calibration
#T = matZC_Estr_cali_np    : (N_obs x N_mat) np.datetime64 array, ON ... 10Y, same as in calibration
#t_J = t_J_np : ECB jump dates (np.datetime64 array), same as in calibration
#########################

labels = ['ON', '2D', '1W', '1M', '3M', '6M', '9M', '1Y', '2Y', '3Y',
          '4Y', '5Y', '6Y', '7Y', '8Y', '9Y', '10Y']
names = ['kappa_xi', 'sigma_xi', 'kappa_theta', 'theta_bar', 'sigma_theta',
         'omega', 'rho', 'sigma', 'lambda_xi', 'lambda_theta']

####### True parameters #######
def make_raw_param(kappa_xi, sigma_xi, kappa_theta, theta_bar, sigma_theta, omega, rho, sigma, lambda_xi, lambda_theta):
    p = (1 - rho / 0.9) / 2
    x_rho = np.log(p / (1 - p))
    return np.array([np.log(kappa_xi), np.log(sigma_xi), np.log(kappa_theta), theta_bar/ 1e-3,
                     np.log(sigma_theta), np.log(omega), x_rho, np.log(sigma),
                     lambda_xi, lambda_theta])

####### Converting back to parameters ########
def to_natural(param):
    return np.array([np.exp(param[0]), np.exp(param[1]), np.exp(param[2]), param[3]*1e-3, np.exp(param[4]),
                     np.exp(param[5]), 0.9 * (1 - 2 * np.exp(param[6]) / (1 + np.exp(param[6]))),
                     np.exp(param[7]), param[8], param[9]])

######### True parameter values (taking form article)############
param_true = make_raw_param(kappa_xi=1.5096, sigma_xi=0.0043006, kappa_theta=1.3673, theta_bar=0.00020781,
                            sigma_theta=0.0033302, omega=0.0020674, rho=-0.85, sigma=0.00040352,
                            lambda_xi=0.00011, lambda_theta=-8.9453*1e-6)

####### Simulation under P #######
def simulate_yields_P(param, t, T, t_J, seed=None):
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

############# Test parameter sensitivity ###########
''' 
We want to test which parameters are hard to estimate, we therefore simulate m times from the same true values. 
Then we calibrate the model and obtain modelimplied estimates. we then compare to the true values and look at 
the distribution
'''

m = 10  # number of simulations

####### Simulate and calibrate m times #######
estimates = []
neg_loglik_est = []
neg_loglik_true = []
converged = []
Time = []

#### inital values ###
rng = np.random.default_rng(0)
pert_size = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0])
# starting value: truth distorted by 0.2, lambdas starts at 0
param0 = param_true + pert_size * rng.standard_normal(len(param_true))
param0[8:] = 0.0
param0 = np.array([ 0.43699076, -5.4754217 ,  0.44092252,  0.22879002, -5.81185679,
       -6.10914449,  3.81614807, -7.62586831,  0.        ,  0.        ])


def show_progress(x):
    iteration[0] += 1
    print(f"iteration {iteration[0]}: -loglik = {neg_loglik(x, t, T, t_J, y_s):.4f}")

#bounds to avoid boundary problems
bounds = [(np.log(1e-3), np.log(20)),     # kappa_xi
          (np.log(1e-6), np.log(0.1)),    # sigma_xi
          (np.log(1e-3), np.log(19)),     # kappa_theta
          (-20, 20),                      # theta_bar
          (np.log(1e-6), np.log(0.1)),    # sigma_theta
          (np.log(1e-6), np.log(0.1)),   # omega
          (-8, 8),                        # x_rho  -> rho within about (-0.9, 0.9)
          (np.log(1e-6), np.log(0.1)),   # sigma (measurement error)
          (-2, 2),                  # lambda_xi
          (-2, 2)]      # lambda_theta

CSV = 'sensitivity_estimates.csv'

####### Starting values: the main start + backup starts with clearly separated kappas #######
def draw_start(seed, min_gap=0.003):
    rng = np.random.default_rng(seed)
    while True:
        p0 = param_true + pert_size * rng.standard_normal(len(param_true))
        p0[8:] = 0.0
        if abs(np.exp(p0[0]) - np.exp(p0[2])) > min_gap:
            return p0

starts = [draw_start(0), draw_start(1), draw_start(2)]      # starts[0] = main start, the others are backups
for k, p0 in enumerate(starts):
    print(f'start {k}: kappa_xi = {np.exp(p0[0]):.3f}, kappa_theta = {np.exp(p0[2]):.3f}')


####### One simulation + calibration, restarting if the optimizer stops early #######
def run_one(s):
    y_s, _ = simulate_yields_P(param_true, t, T, t_J, seed=100 + s)
    y_s = y_s.to_numpy()
    nll_true = neg_loglik(param_true, t, T, t_J, y_s)

    t0 = time.time()
    for k, p0 in enumerate(starts):
        res = minimize(neg_loglik, p0, args=(t, T, t_J, y_s), method='L-BFGS-B', bounds=bounds,
                       options={'maxiter': 500, 'ftol': 1e-11, 'gtol': 1e-4})
        if res.fun <= nll_true + 0.01:       # found an optimum at least as good as the truth: done
            break

    return dict(sim=s, seed=100 + s, estimate=to_natural(res.x), neg_loglik_est=res.fun,
                neg_loglik_true=nll_true, converged=res.success, nit=res.nit,
                start_used=k, failed=res.fun > nll_true + 0.01, Time=time.time() - t0)


####### Saving: merge with what is already in the csv #######
def to_frame(results, extra=('seed', 'start_used')):
    df = pd.DataFrame([q['estimate'] for q in results], columns=names)
    for key in ['neg_loglik_est', 'neg_loglik_true', 'converged', 'nit', 'failed', *extra]:
        df[key] = [q[key] for q in results]
    if 'start' in results[0]:                                  # store the starting values too, if given
        df[[f'start_{p}' for p in names]] = np.array([q['start'] for q in results])
    df['minutes'] = [q['Time'] / 60 for q in results]
    return df.rename(columns={'neg_loglik_est': 'neg_loglik'})

def save_merged(new_df, csv=CSV, key='seed'):
    if os.path.exists(csv):
        old = pd.read_csv(csv)
        if key not in old.columns:
            raise ValueError(f'{csv} has no column {key}: rename the old file before appending')
        old = old[~old[key].isin(new_df[key])]                 # a rerun replaces its old row
        new_df = pd.concat([old, new_df], ignore_index=True)
    new_df.sort_values(key).to_csv(csv, index=False)


####### Run a batch #######
def run_batch(ids, job=run_one, csv=CSV, key='seed', extra=('seed', 'start_used')):
    ids = list(ids)
    n_jobs = min(len(ids), os.cpu_count() - 1)
    print('running', len(ids), 'jobs on', n_jobs, 'cores')
    results = []
    for r in Parallel(n_jobs=n_jobs, verbose=10, return_as='generator')(delayed(job)(s) for s in ids):
        results.append(r)
        print(f"{key} {r[key]} done in {r['Time'] / 60:.1f} min, -loglik = {r['neg_loglik_est']:.3f}, "
              f"truth = {r['neg_loglik_true']:.3f}, iterations = {r['nit']}, failed = {r['failed']}")
        save_merged(to_frame(results, extra), csv, key)
    return pd.read_csv(csv)

old = pd.read_csv(CSV)
failed_sims = (old.loc[old['neg_loglik'] > old['neg_loglik_true'] + 0.01, 'seed'] - 100).tolist()
estimates = run_batch(failed_sims)

# 2) the next 10 simulations (seeds 110-119), appended
estimates = run_batch(range(80, 100))

### NOT used but does it not parallel #######
for s in range(m):
    # simulate a new dataset from the true parameters
    y_s, _ = simulate_yields_P(param_true, t, T, t_J, seed=100 + s)
    y_s = y_s.to_numpy()

    iteration = [0]
    # calibrate on the simulated data
    start = time.time()
    res = minimize(neg_loglik, param0, args=(t, T, t_J, y_s), method='L-BFGS-B', bounds=bounds,
                   callback=show_progress, options={'maxiter': 500, 'ftol': 1e-11, 'gtol': 1e-4})
    end = time.time()
    print( (end-start)/60)


    Time.append(end-start)
    estimates.append(to_natural(res.x))
    neg_loglik_est.append(res.fun)
    neg_loglik_true.append(neg_loglik(param_true, t, T, t_J, y_s))
    converged.append(res.success)
    print(f'simulation {s + 1}/{m} done, converged: {res.success}')

####### Compare with the true values #######
true_nat = pd.Series(to_natural(param_true), index=names)
error = estimates.iloc[:,0:10] - true_nat

summary = pd.DataFrame({
    'true': true_nat,
    'mean': estimates.iloc[:,0:10] .mean(),
    'median': estimates.iloc[:,0:10] .median(),
    'bias': error.mean(),
    'std': estimates.iloc[:,0:10] .std(),
    'RMSE': np.sqrt((error ** 2).mean()),
    'q2.5%': estimates.iloc[:,0:10].quantile(0.025),
    'q97.5%': estimates.iloc[:,0:10].quantile(0.975),
})
summary['rel. bias'] = summary['bias'] / true_nat.abs()
summary['rel. RMSE'] = summary['RMSE'] / true_nat.abs()  # main ranking: higher = harder to estimate
summary = summary.sort_values('rel. RMSE', ascending=False)
summary.to_csv('sensitivity_summary.csv')
print(summary)

####### Distribution of the estimates #######
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
for ax, p in zip(axes.ravel(), names):
    ax.hist(estimates[p], bins=20, edgecolor='white')
    ax.axvline(true_nat[p], color='red', label='true')
    ax.axvline(estimates[p].mean(), color='black', linestyle='--', label='mean')
    ax.set_title(p)
axes[0, 0].legend()
plt.suptitle(f'Distribution of estimates over {m} simulations')
plt.tight_layout()
#plt.savefig('sensitivity_histograms.png', dpi=150)
plt.show()

#relative errors on a common scale, so parameters can be compared directly
rel_error = error / true_nat.abs()
fig, ax = plt.subplots(figsize=(11, 5))
ax.boxplot([rel_error[p] for p in summary.index], labels=summary.index)
ax.axhline(0, color='red', linewidth=1)
ax.set_ylabel('(estimate - true) / |true|')
ax.set_title('Relative estimation error, sorted by relative RMSE')
plt.xticks(rotation=45)
plt.tight_layout()
#plt.savefig('sensitivity_boxplot.png', dpi=150)
plt.show()

#correlation between estimates: strongly correlated pairs trade off against each other
corr = estimates.corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=90)
ax.set_yticks(range(len(names)), names)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=7)
fig.colorbar(im)
ax.set_title('Correlation of estimates across simulations')
plt.tight_layout()
plt.savefig('sensitivity_correlation.png', dpi=150)
plt.show()

############# Test staring value sensitivity ###########
''' 
We want to test the effect of starting values in the esimation calibration, from before we concluded that the 
MPR and mean reversion parameters are hard to identify, partly because the MPR have a very flat likelihood and 
prtly becasue the mean reversion parameters might be bias. We now check the effect of varying starting values 
'''

CSV_SV = 'startvalue_estimates.csv'

####### One fixed simulated dataset #######
y_sv, _ = simulate_yields_P(param_true, t, T, t_J, seed=1)
y_sv = y_sv.to_numpy()
nll_true_sv = neg_loglik(param_true, t, T, t_J, y_sv)

####### One calibration from starting value s (same data every time, no restart) #######
def run_one_sv(s):
    p0 = draw_start(1000 + s)            # own seed per start: reproducible when appending batches
    t0 = time.time()
    res = minimize(neg_loglik, p0, args=(t, T, t_J, y_sv), method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': 500, 'ftol': 1e-11, 'gtol': 1e-4})
    return dict(start_id=s, estimate=to_natural(res.x), start=to_natural(p0),
                neg_loglik_est=res.fun, neg_loglik_true=nll_true_sv, converged=res.success,
                nit=res.nit, failed=res.fun > nll_true_sv + 0.01, Time=time.time() - t0)

estimates_startval = run_batch(range(40, 60), job=run_one_sv, csv=CSV_SV, key='start_id', extra=('start_id',))
sv = estimates_startval
#removing rows where the calibration did not converge or where the likelihood is worse than the true
keep = (sv['converged']) & (sv['neg_loglik'] <= sv['neg_loglik_true'] + 0.01)
sv_clean = sv[keep].reset_index(drop=True)

error_sv = sv_clean.iloc[:,0:10] - true_nat
likelihood_error =  sv_clean.iloc[:,10] - sv_clean.iloc[:,11]
likelihood_mean =sv_clean.iloc[:,10].mean()
likelihood_std = sv_clean.iloc[:,10].std()
likelihood_error.mean()
likelihood_error.std()



summary_sv = pd.DataFrame({
    'true': true_nat,
    'mean': sv_clean.iloc[:,0:10] .mean(),
    'bias': error_sv.mean(),
    'std': sv_clean.iloc[:,0:10] .std(),
    'RMSE': np.sqrt((error_sv ** 2).mean()),
})



######################### OLD CODE not used #####################
y_s, _ = simulate_yields_P(param_true, t, T, t_J, seed=1)
y_s = y_s.to_numpy()

####### Calibrate m times from different starting values #######
rng = np.random.default_rng(0)
pert_size = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0])

estimates_startval = []
starts_startval = []
neg_loglik_est_startval = []
converged_startval = []

for s in range(m):
    # starting value: truth distorted by 20% (new draw each run), MPR (lambda) starts at 0
    param0 = param_true + pert_size * rng.standard_normal(len(param_true))
    param0[8:] = 0.0


    iteration = [0]
    # calibrate on the same data but different starting values
    start = time.time()
    res = minimize(neg_loglik, param0, args=(t, T, t_J, y_s), method='L-BFGS-B', bounds=bounds,
                   callback=show_progress, options={'maxiter': 500, 'ftol': 1e-11, 'gtol': 1e-4})
    end = time.time()

    estimates_startval.append(to_natural(res.x))
    starts_startval.append(to_natural(param0))
    neg_loglik_est_startval.append(res.fun)
    converged_startval.append(res.success)
    print(f'start {s + 1}/{m} done, -loglik = {res.fun:.3f}, converged: {res.success}')

estimates_startval = pd.DataFrame(estimates_startval, columns=names)
starts_startval = pd.DataFrame(starts_startval, columns=names)
estimates_startval['neg_loglik'] = neg_loglik_est_startval
estimates_startval.to_csv('startvalue_estimates.csv', index=False)
starts_startval.to_csv('startvalue_starts.csv', index=False)

neg_loglik_est = np.array(neg_loglik_est_startval)



summary = pd.DataFrame({
    'true': true_nat,
    'mean': est.mean(),
    'median': est.median(),
    'bias': error.mean(),
    'std': est.std(),
    'RMSE': np.sqrt((error ** 2).mean()),
    'q2.5%': est.quantile(0.025),
    'q97.5%': est.quantile(0.975),
})
summary['rel. bias'] = summary['bias'] / true_nat.abs()
summary['rel. RMSE'] = summary['RMSE'] / true_nat.abs()
summary['rel. std'] = summary['std'] / true_nat.abs()  # spread caused by the starting values alone
summary = summary.sort_values('rel. std', ascending=False)
summary.to_csv('startvalue_summary.csv')
print(summary)

############# Test the impact on term structure ###########

#test the fitted values:

param_test = estimates_startval.iloc[1,0:10].to_numpy()
param_test = make_raw_param(*param_test)
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_test, t, T, t_J)
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y_s, d, Z, Sigma, b, M, Omega, a_int, P_int)

#y = yEster_cali.to_numpy() #from calibration
N_obs, N_mat = y_s.shape
yfit_tt = np.full((N_obs, N_mat), np.nan)
for i in range(N_obs):
    yfit_tt[i, :] = d[:, i] + Z[:, :, i] @ filtered_alpha[:, i]

error_test = (y_s - yfit_tt)[5:]
sigma_bp = 1e4 * np.exp(param_test[7])
(1e4 * np.sqrt((error_test ** 2).mean(0)))/sigma_bp
# test the predicted values:
#--One-step-ahead fit: y_hat_{t|t-1} = d_t + Z_t a_{t|t-1}  (info up to t-1)--
#innovations are v_t = y_t - d_t - Z_t a_{t|t-1}, so the prediction is y_t - v_t
yfit_tt1 = y_s - innovations.T

import matplotlib.pyplot as plt
col_idx = [0, 1, 2, 3]
labels = ['ON', 'TN', '1W', '1M']
dates = pd.to_datetime(t)
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for ax, j, lab in zip(axes.flat, col_idx, labels):
    ax.plot(dates, y_s[:, j], 'k-', lw=1.0, label='Observed')
    ax.plot(dates, yfit_tt[:, j], 'b-', lw=1.0, label=r'Filtered fit $Z_t a_{t|t} + d_t$')
    ax.plot(dates, yfit_tt1[:, j], 'r--', lw=0.8, label=r'One-step-ahead $Z_t a_{t|t-1} + d_t$')
    ax.set_title(lab)
    ax.grid(True, alpha=0.3)
axes[0, 0].legend(loc='best', fontsize=8)
fig.tight_layout()
plt.show()