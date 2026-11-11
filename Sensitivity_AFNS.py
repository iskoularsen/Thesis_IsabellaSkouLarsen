import numpy as np
import pandas as pd
from StateSpaceModel_AFNS import NS_trans_loadings, unpack_params_AFNS

a_int, P_int, A, B, H_chol, b, M, Omega = StateSpacemodel_AFNS(param_hat_NS, t, T, "independent")
loglik, filtered_alpha, filtered_P, innovations, innov_cov = kalman_filter_loglik(y, A, B, H_chol, b, M, Omega, a_int, P_int)

h_shift = 1
def sensitivity_fun_AFNS(Large_moves, h_shift, t, t_J, ESTRZY, params_NS, B, filtered_alpha, ModelType):
    y = ESTRZY.to_numpy(float)
    N_mat = y.shape[1]

    surprises_dates = Large_moves["date"].reset_index(drop=True) # ∆f_t = f_{t+1} - f_t, so the surprise is at t, and the jump is at t+1
    delta_f = Large_moves["M1"].reset_index(drop=True).to_numpy() * 1e-4  # bp -> decimals
    n_surprises = len(surprises_dates)

    #positions of event dates in t
    index1 = pd.Index(t).get_indexer(surprises_dates) # t
    index2 = index1 + h_shift # t+h

    #timestep: h, first jumping date: T_1, time to first jumping date: tau_J
    h = pd.Series( (t[index2].values - surprises_dates.values) / np.timedelta64(1, 'D') / 365,
        index=surprises_dates.index,) # h in years
    T1 = surprises_dates.apply(lambda t_0: t_J[t_J > t_0].min()) # for jump date efter the surprise date
    tau_J = (T1 - surprises_dates) / np.timedelta64(1, 'D') / 365 # T_1 - t in years

    # --- calibrated parameters (computed once) ---
    lamda_NS, KP_NS, thetaP_NS, Sigma_NS, Sigma_xi_NS = unpack_params_AFNS(params_NS, ModelType)
    B0 = np.array([1.0, 1.0, 0.0])

    #observed h-step yield changes y(t+h) - y(t)
    dy_obs = y[index2] - y[index1]

    Beta_AFNS, E_dy_AFNS, E_dy_df_AFNS, R_h_AFNS = (np.full((N_mat, n_surprises), np.nan) for _ in range(4))

    for i in range(len(surprises_dates)):
        X_t = filtered_alpha[:,index1[i]]

        Jumpdate_t = tau_J[i] # T_1 - t in years
        h_size = h[i] # h

        Lambda_NS_h, Q_NS_h, mu_NS_h = NS_trans_loadings(KP_NS, Sigma_NS, thetaP_NS, h_size)  #Lambda_NS = exp(-K*h)
        Lambda_NS_J, Q_NS_J, mu_NS_J = NS_trans_loadings(KP_NS, Sigma_NS, thetaP_NS, Jumpdate_t-h_size)  #Lambda_NS_J = exp(-K*(T_1-t-h))
        B_h = B[:, :, index2[i]]

        #for all maturities calculate beta
        Cov_t = B_h @ Q_NS_h @ Lambda_NS_J.T @ B0
        var_t = B0.T @ Lambda_NS_J @ Q_NS_h @ Lambda_NS_J.T @ B0
        Beta_AFNS[:,i] = Cov_t/var_t

        #for all maturitues we calculate E_t^P[∆_hy(t,T)]:
        E_dy_AFNS[:, i] = B_h @ (np.identity(3) - Lambda_NS_h) @ (thetaP_NS - X_t)

        #for all maturitues we calculate E_t^P[∆_hy(t,T)|∆f_t]
        E_dy_df_AFNS[:, i] = E_dy_AFNS[:, i] + Beta_AFNS[:, i] * delta_f[i]

        #now finding the residual: ∆_hy(t,T) - E_t^P[∆_hy(t,T)|∆f_t]
        R_h_AFNS[:, i] = dy_obs[i,:] - E_dy_df_AFNS[:, i]
    return dict(dates=surprises_dates, delta_f_bp=delta_f, Beta_DJTA=Beta_AFNS,
                E_dy=E_dy_AFNS, E_dy_df=E_dy_df_AFNS, dy_obs=dy_obs.T, R_h=R_h_AFNS, X_P_hat=thetaP_NS)

out = sensitivity_fun_AFNS(Large_moves_roll_ecb, h_shift, t, t_J, ESTRZY, param_hat_NS, B, filtered_alpha, "correlated")

# -------------------
# --- figure 1 ------
# -------------------
out_dates = out["dates"]
k = 24 # 2022/07/19
#k = 90  # 2023/08/31
out_model_bp = out["E_dy_df"][:, k] * 1e4          # E_t[Δy | Δf], bp
out_real_bp  = out["dy_obs"][:, k] * 1e4           # realized Δy, bp
out_df_bp    = out["delta_f_bp"][k] * 1e4          # Δf (stored in decimals) -> bp

x = np.arange(1, len(maturities) + 1)
fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(x, out_model_bp, '+-', lw=2, label='DJTA')
ax1.plot(x, out_real_bp, 'o:', lw=2, label='realized')
ax1.axhline(0, color='grey', lw=0.5)
ax1.set_xticks(x, maturities)
ax1.set_xlim(1, len(maturities))
#ax1.set_ylim(-1, 35)
ax1.set_ylabel('bp')
ax1.set_title(f"t = 2023/08/31;  $\\Delta f_t$ = {out_df_bp:.2f} bps")
ax1.legend()
plt.show()

# -------------------
# --- figure 2 ------
# -------------------
beta_DJTA_mean = np.nanmean(out["Beta_DJTA"], axis=1)  # mean over up AND down moves

import statsmodels.api as sm
beta_linreg = np.full(N_mat, np.nan)
ci_low = np.full(N_mat, np.nan)
ci_high = np.full(N_mat, np.nan)
for j in range(N_mat):
    X = out["delta_f_bp"].reshape(-1, 1) * 1e4   # Δf as a column vector
    y = out["dy_obs"][j, :]   * 1e4       # Δy for maturity j in bp
    res = sm.OLS(y, sm.add_constant(X)).fit()
    beta_linreg[j] = res.params[1]
    ci_low[j] , ci_high[j]  = res.conf_int(0.05)[1]


fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(x, beta_DJTA_mean, '+:', lw=2, label=r'mean($\beta^{DJTA}(t,\tau)$)')
ax2.plot(x, beta_linreg, '+:', lw=2, label=r'($\beta(\tau)$)')
ax2.plot(x, ci_low, lw=2, label=r'($conf low$)')
ax2.plot(x, ci_high, lw=2, label=r'($conf high$)')
ax2.set_xticks(x, maturities)
ax2.set_xlim(1, len(maturities))
ax2.set_ylim(-0.5, 3.5)
ax2.legend()
plt.show()


