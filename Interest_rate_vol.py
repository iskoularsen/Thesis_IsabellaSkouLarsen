from operator import index

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


###############################
########## Emperical ###########
################################
curve = pd.ExcelFile("estr_zero_curve.xlsx")
cols = ["ON", "TN", "1W", "1M", "3M", "6M", "9M",
        "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]
Y   = pd.read_excel(curve, sheet_name="Yield",    index_col=0)[cols].sort_index()   # continuous, days/365
Y.index = pd.to_datetime(Y.index)
t = Y.index.to_series()

y_rates = Y.sort_index()
# weekly origins: every Friday until 1 year before the end of the sample
fridays = pd.date_range(Y.index[0], Y.index[-1] - pd.Timedelta(weeks=52), freq="W-FRI")

# last available ROW on or before each date (same as searchsorted(..., "right") - 1)
y_origin = Y.reindex(fridays, method="ffill")
y_target = Y.reindex(fridays + pd.Timedelta(weeks=52), method="ffill")
y_target.index = fridays                         # label by origin

diff_weekly = (y_target - y_origin).dropna()      # 1-year changes, indexed by origin

weekly_rates = y_rates.resample("W-FRI").last()
Monthly_rates = y_rates.resample("ME").last()

diff_weekly = weekly_rates.diff(52).dropna()
sd_diff_weekly=  diff_weekly.std()*10000
diff_monthly = Monthly_rates.diff(12).dropna()
daily_rates= y_rates.diff(1).dropna()
sd_daily_rates=  daily_rates.std()*10000

afv_weekly = (diff_weekly - diff_weekly.median()).abs()
afv_mothly = (diff_monthly - diff_monthly.median()).abs()

quan_weekly = afv_weekly.quantile([0.90, 0.95, 0.99])
quan_weekly_test = diff_weekly.quantile([0.90, 0.95, 0.99])
quan_mothly = afv_mothly.quantile([0.90, 0.95, 0.99])

####################################################
################### Simulation #####################
####################################################
#simulating the whole period based on the parameters
param_whole = np.array([-0.80611067 ,-6.17217923 , 0.45352228 , 0.46072414, -4.77453381, -6.31261198,
 10.82185984, -7.48965285 , 0.08507652 ,-0.35124194])

#from calibration file
t = t_y_np
T = matZC_Estr_cali_np
t_J = t_J_np
labels = ['ON', '2D', '1W', '1M', '3M', '6M', '9M', '1Y', '2Y', '3Y',
          '4Y', '5Y', '6Y', '7Y', '8Y', '9Y', '10Y']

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

#onetime simulation
y_sim, alpha_true = simulate_yields_P(param_whole, t, T, t_J, seed=1)
y = y_sim.to_numpy()

#finding the distribution
N = 1000
qs = [0.90, 0.95, 0.99]
sim_q = []
for k in range(N):
    y_sim, _ = simulate_yields_P(param_whole, t, T, t_J, seed=k)
    w = y_sim.resample("W-FRI").last().diff(52).dropna()
    sim_q.append((w - w.median()).abs().quantile(qs))
sim_q = pd.concat(sim_q, keys=range(N), names=["sim", "q"])

band = sim_q.groupby(level="q").quantile([0.05, 0.50, 0.95])
band = band.rename(columns={"2D": "TN"})
# compare row by row with quan_weekly
hist = quan_weekly[cols]
lo   = band.xs(0.05, level=1)[cols]
mid  = band.xs(0.50, level=1)[cols]
hi   = band.xs(0.95, level=1)[cols]

# matrices and filtered states at the full-sample estimates (3F shown; 4F works the same)
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_whole, t, T, t_J)
y = yEster_cali.to_numpy()
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(
    y, d, Z, Sigma, b, M, Omega, a_int, P_int)

def h_step(i0, k):
    """Model mean and variance of the yields at observation k, given information at observation i0."""
    a = filtered_alpha[:, i0].copy()                 # a_{t|t}
    P = filtered_P[:, :, i0].copy()                  # P_{t|t}
    for j in range(i0, k):
        a = b[:, j] + M[:, :, j] @ a                 # mean forward
        P = M[:, :, j] @ P @ M[:, :, j].T + Omega[:, :, j] @ Omega[:, :, j].T   # variance forward
    Zk = Z[:, :, k]
    S  = Sigma[:, :, k]                              # Sigma_i = (sigma*I, 0)
    mean = d[:, k] + Zk @ a
    var  = np.einsum("nk,kl,nl->n", Zk, P, Zk) + np.diag(S @ S.T)
    return mean, var
dates = pd.DatetimeIndex(t)
# every Friday from the start of the sample until 1 year before its end
fridays = pd.date_range(dates[0], dates[-1] - pd.Timedelta(weeks=52), freq="W-FRI")

rows = []
for o in fridays:
    i0 = dates.searchsorted(o, side="right") - 1
    k  = dates.searchsorted(o + pd.Timedelta(weeks=52), side="right") - 1
    mean, var = h_step(i0, k)                       # model mean and variance of y at t+1y
    rows.append((mean - y[i0], var, y[k] - y[i0]))  # m_t, v_t, actual change (A)

m  = np.array([r[0] for r in rows])
v = np.array([r[1] for r in rows])
dy = np.array([r[2] for r in rows])

rng = np.random.default_rng(0)
sim = m[:, None, :] + np.sqrt(v)[:, None, :] * rng.standard_normal((len(m), 500, m.shape[1]))
sim = pd.DataFrame(sim.reshape(-1, m.shape[1]), columns=maturities)
emp = pd.DataFrame(dy, columns=maturities)

q_model = (sim - sim.median()).abs().quantile([0.90, 0.95, 0.99]) * 1e4
q_emp   = (emp - emp.median()).abs().quantile([0.90, 0.95, 0.99]) * 1e4

from scipy.stats import norm
def exceedance(m, v, dy, p):
    z = norm.ppf((1 + p) / 2)
    return pd.Series((np.abs(dy - m) > z * np.sqrt(v)).mean(axis=0), index=cols)

bt = pd.DataFrame({f"{int(p*100)}%": exceedance(m, v, dy, p) for p in [0.95, 0.99]}) * 100
print(bt.round(1))

#### BENCHMARK ####
param_AFNS_whole_ind = np.array([-0.62011036, -2.71056206, -1.94610113, -1.45852635,  0.03047175,
       -0.01036217, -0.01046774, -5.86876079, -5.47078208, -4.16398804,
       -7.26679632])

a_int, P_int, A, B, H_chol, b, M, Omega = StateSpacemodel_AFNS(param_AFNS_whole_ind, t, T, "independent")
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, A, B, H_chol, b, M, Omega, a_int, P_int)
def h_step_AFNS(i0, k):
    """Model mean and variance of the yields at observation k, given information at observation i0."""
    a = filtered_alpha[:, i0].copy()                 # a_{t|t}
    P = filtered_P[:, :, i0].copy()                  # P_{t|t}
    for j in range(i0, k):
        a = b[:, j] + M[:, :, j] @ a                 # mean forward
        P = M[:, :, j] @ P @ M[:, :, j].T + Omega[:, :, j] @ Omega[:, :, j].T   # variance forward
    Zk = B[:, :, k]
    S  = H_chol[:, :, k]                              # Sigma_i = (sigma*I, 0)
    mean = A[:, k] + Zk @ a
    var  = np.einsum("nk,kl,nl->n", Zk, P, Zk) + np.diag(S @ S.T)
    return mean, var
rows_AFNS = []
for o in fridays:
    i0 = dates.searchsorted(o, side="right") - 1
    k  = dates.searchsorted(o + pd.Timedelta(weeks=52), side="right") - 1
    mean, var = h_step_AFNS(i0, k)                       # model mean and variance of y at t+1y
    rows_AFNS.append((mean - y[i0], var, y[k] - y[i0]))  # m_t, v_t, actual change (A)

m_AFNS  = np.array([r[0] for r in rows_AFNS])
v_AFNS = np.array([r[1] for r in rows_AFNS])
dy_AFNS = np.array([r[2] for r in rows_AFNS])

rng = np.random.default_rng(0)
sim_AFNS = m_AFNS[:, None, :] + np.sqrt(v_AFNS)[:, None, :] * rng.standard_normal((len(m_AFNS), 500, m_AFNS.shape[1]))
sim_AFNS = pd.DataFrame(sim_AFNS.reshape(-1, m_AFNS.shape[1]), columns=maturities)
emp_AFNS = pd.DataFrame(dy_AFNS, columns=maturities)

q_model_AFNS = (sim_AFNS - sim_AFNS.median()).abs().quantile([0.90, 0.95, 0.99]) * 1e4
q_emp_AFNS   = (emp_AFNS - emp_AFNS.median()).abs().quantile([0.90, 0.95, 0.99]) * 1e4

#####################################################
############# TRYING A DIFFERNT HORIZON #############
#####################################################
#3F model
a_int, P_int, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(param_hat_whole_old, t, T, t_J)
y = yEster_cali.to_numpy()
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(
    y, d, Z, Sigma, b, M, Omega, a_int, P_int)

fridays_10d = pd.date_range(dates[0], dates[-1] - pd.Timedelta(weeks=2), freq="W-FRI")

#try 10 days
rows_10d = []
for o in fridays_10d:
    i0 = dates.searchsorted(o, side="right") - 1
    k  = dates.searchsorted(o + pd.Timedelta(days=10), side="right") - 1
    mean, var = h_step(i0, k)                       # model mean and variance of y at t+1y
    rows_10d.append((mean - y[i0], var, y[k] - y[i0]))  # m_t, v_t, actual change (A)

m_10d  = np.array([r[0] for r in rows_10d])
v_10d = np.array([r[1] for r in rows_10d])
dy_10d = np.array([r[2] for r in rows_10d])

rng_10d = np.random.default_rng(0)
sim_10d = m_10d[:, None, :] + np.sqrt(v_10d)[:, None, :] * rng_10d.standard_normal((len(m_10d), 500, m_10d.shape[1]))
sim_10d = pd.DataFrame(sim_10d.reshape(-1, m.shape[1]), columns=maturities)
emp_10d = pd.DataFrame(dy_10d, columns=maturities)

q_model_10d = (sim_10d - sim_10d.median()).abs().quantile([0.90, 0.95, 0.99]) * 1e4
q_emp_10d   = (emp_10d - emp_10d.median()).abs().quantile([0.90, 0.95, 0.99]) * 1e4

bt_10d = pd.DataFrame({f"{int(p*100)}%": exceedance(m_10d, v_10d, dy_10d, p) for p in [0.95, 0.99]}) * 100
print(bt_10d.round(1))


##benchmark
rows_AFNS_10d = []
for o in fridays_10d:
    i0 = dates.searchsorted(o, side="right") - 1
    k  = dates.searchsorted(o + pd.Timedelta(days = 10), side="right") - 1
    mean, var = h_step_AFNS(i0, k)                       # model mean and variance of y at t+1y
    rows_AFNS_10d.append((mean - y[i0], var, y[k] - y[i0]))  # m_t, v_t, actual change

m_AFNS_10d  = np.array([r[0] for r in rows_AFNS_10d])
v_AFNS_10d = np.array([r[1] for r in rows_AFNS_10d])
dy_AFNS_10d = np.array([r[2] for r in rows_AFNS_10d])

rng = np.random.default_rng(0)
sim_AFNS_10d = m_AFNS_10d[:, None, :] + np.sqrt(v_AFNS_10d)[:, None, :] * rng.standard_normal((len(m_AFNS_10d), 500, m_AFNS_10d.shape[1]))
sim_AFNS_10d = pd.DataFrame(sim_AFNS_10d.reshape(-1, m_AFNS_10d.shape[1]), columns=maturities)
emp_AFNS_10d = pd.DataFrame(dy_AFNS_10d, columns=maturities)

q_model_AFNS_10d = (sim_AFNS_10d - sim_AFNS_10d.median()).abs().quantile([0.90, 0.95, 0.99]) * 1e4
q_emp_AFNS_10d = (emp_AFNS_10d - emp_AFNS_10d.median()).abs().quantile([0.90, 0.95, 0.99]) * 1e4

bt_AFNS_10d = pd.DataFrame({f"{int(p*100)}%": exceedance(m_AFNS_10d, v_AFNS_10d, dy_AFNS_10d, p) for p in [0.95, 0.99]}) * 100
print(bt_AFNS_10d.round(1))

######################################
### PLOTTING 10D SD OF 0N AND 10Y ####
######################################
#we want to plot the 10 d variance of the model agains the emperical variance across time for
origins = fridays_10d[:len(v_10d)]
#we have the variance v_10d for the model
v_3F_10d_ON = pd.DataFrame(v_10d[:,0], index=origins)
v_3F_10d_ON_mean = v_3F_10d_ON.rolling(52, min_periods = 52, center= True).mean()
sd_3F_10d_ON = np.sqrt(v_3F_10d_ON_mean)
#We have dy_10d which is the 10 day emperical change, take the first 52 weeks find sd and roll forward
dy_10d_ON = dy_10d[:,0]
dy_10d_ON = pd.DataFrame(dy_10d_ON,  index=origins)
sd_dy_10d_ON = dy_10d_ON.rolling(52,min_periods = 52, center = True ).std()
#benchmark model
v_AFNS_10d_ON = pd.DataFrame(v_AFNS_10d[:,0], index=origins)
v_AFNS_10d_ON_mean = v_AFNS_10d_ON.rolling(52, min_periods = 52, center= True).mean()
sd_AFNS_10d_ON = np.sqrt(v_AFNS_10d_ON_mean)

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(origins, sd_dy_10d_ON*10000,  lw=1.5, label="Historical")
ax.plot(origins,  sd_3F_10d_ON*10000, lw=1.5, ls="--", label="3F model")
ax.plot(origins,  sd_AFNS_10d_ON*10000, lw=1.5, ls="--", label="AFNS model")
ax.set_ylabel("ON: sd of 10-day change (bp)")
ax.legend(frameon=False); plt.tight_layout(); plt.show()


#we have the variance v_10d for the model
v_3F_10d_10Y = pd.DataFrame(v_10d[:,16], index=origins)
v_3F_10d_10Y_mean = v_3F_10d_10Y.rolling(52, min_periods = 52, center= True).mean()
sd_3F_10d_10Y = np.sqrt(v_3F_10d_10Y_mean)
#We have dy_10d which is the 10 day emperical change, take the first 52 weeks find sd and roll forward
dy_10d_10Y = dy_10d[:,16]
dy_10d_10Y = pd.DataFrame(dy_10d_10Y,  index=origins)
sd_dy_10d_10Y = dy_10d_10Y.rolling(52,min_periods = 52, center = True ).std()
#benchmark model
v_AFNS_10d_10Y = pd.DataFrame(v_AFNS_10d[:,16], index=origins)
v_AFNS_10d_10Y_mean = v_AFNS_10d_10Y.rolling(52, min_periods = 52, center= True).mean()
sd_AFNS_10d_10Y = np.sqrt(v_AFNS_10d_10Y_mean)

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(origins, sd_dy_10d_10Y*10000,  lw=1.5, label="Historical")
ax.plot(origins,  sd_3F_10d_10Y*10000, lw=1.5, ls="--", label="3F model")
ax.plot(origins,  sd_AFNS_10d_10Y*10000, lw=1.5, ls="--", label="AFNS model")
ax.set_ylabel("ON: sd of 10-day change (bp)")
ax.legend(frameon=False); plt.tight_layout(); plt.show()

#all together
import matplotlib.dates as mdates

fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

axes[0].plot(origins, sd_dy_10d_ON * 1e4,   color=colors[3], lw=1.5,   label="Historical")
axes[0].plot(origins, sd_3F_10d_ON * 1e4,   color=colors[0], lw=1.5,  label="3F model")
axes[0].plot(origins, sd_AFNS_10d_ON * 1e4, color=colors[2], lw=1.5,   label="AFNS model")
axes[0].set_ylabel("ON: sd of 10-day change (bp)")
axes[0].legend(frameon=False, loc="upper right")

axes[1].plot(origins, sd_dy_10d_10Y * 1e4,   color=colors[3], lw=1.5,          label="Historical")
axes[1].plot(origins, sd_3F_10d_10Y * 1e4,   color=colors[0], lw=1.5, label="3F model")
axes[1].plot(origins, sd_AFNS_10d_10Y * 1e4, color=colors[2], lw=1.5,   label="AFNS model")
axes[1].set_ylabel("10Y: sd of 10-day change (bp)")
axes[1].legend(frameon=False, loc="upper right")

axes[1].xaxis.set_major_locator(mdates.YearLocator())
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.show()

######################################
##### Model implied NOT USED #########
######################################


#using the forecast
forecasts_1Y = pd.read_csv("forecasts_1Y.csv", parse_dates=["origin", "target_date"])
forecasts_1Y = forecasts_1Y.set_index("origin").sort_index()   # or "target_date"
maturities = ["ON", "TN", "1W", "1M", "3M", "6M", "9M", "1Y", "2Y", "3Y",
              "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]
forecasts_1Y_pivot = pd.pivot_table(forecasts_1Y, values="error", index="origin",
                                    columns="maturity", aggfunc="first")[maturities]
#forecasts_1Y_pivot = pd.pivot_table( forecasts_1Y, values="error", index=["origin"], columns=["maturity"], aggfunc="sum")

weekly_rates_model = forecasts_1Y_pivot.resample("W-FRI").last()
Monthly_rates_model = forecasts_1Y_pivot.resample("ME").last()

afv_weekly_model = (weekly_rates_model - weekly_rates_model.median()).abs()
afv_mothly_model = (Monthly_rates_model - Monthly_rates_model.median()).abs()

quan_weekly_model = afv_weekly_model.quantile([0.90, 0.95, 0.99])
#quan_weekly_test = diff_weekly.quantile([0.90, 0.95, 0.99])
quan_mothly_model = afv_mothly_model.quantile([0.90, 0.95, 0.99])