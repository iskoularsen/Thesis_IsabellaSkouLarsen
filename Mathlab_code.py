"""
Python port of the MATLAB large-move / sensitivity script -- 3F (DJTA) model only.

Pipeline (same as the MATLAB script):
  1. Delta_OIS  = 100 * diff(OIS_MP1.mid)            (bps), NaNs dropped
  2. clean()    : drop dates in [meeting + time_interval[0], meeting + time_interval[1]]
  3. DJ_d / DJ_u: OIS changes strictly below the 5th / above the 95th percentile
  4. Delta_Ester = 1e4 * diff(yEster)  (bps), cleaned with the same window
  5. compute_Delta(): on each large-move date, observed dy vs model E[dy | dF]
  6. Table 1, regression (1), Figure 2 (3F part), Figure 4

Variable names follow the MATLAB code so you can map them to your own notation.

----------------------------------------------------------------------------
INPUTS. MATLAB tables/datetimes cannot be read by scipy, so export them once:

    load data.mat
    writetable(table(OISZCMP1.Date, OISZCMP1.mid, 'VariableNames', {'Date','mid'}), 'ois_mp1.csv');
    writetable(table(BCE_meetings(:), 'VariableNames', {'Date'}), 'ecb_meetings.csv');

    load calibrated_model.mat
    t_y_num = datenum(t_y);  t_J_num = datenum(t_J);
    save('calibrated_model_py.mat', 'k_xi','k_theta','theta_bar','sig_xi','sig_theta','rho', ...
         'State','Z','d','yEster','t_y_num','t_J_num', '-v7');

Expected shapes: State (>=2, T), Z (>=17, >=2, T), d (>=17, T), yEster (T, 17).
If your own Python objects already hold these, just build the `cal` dict yourself.
----------------------------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.integrate import quad_vec
from scipy.io import loadmat
from scipy import stats

DAYS_PER_YEAR = 365.2425  # MATLAB years(duration) uses the mean Gregorian year
MATURITIES = ['1d', '2d', '1w', '1m', '3m', '6m', '9m', '1y', '2y', '3y',
              '4y', '5y', '6y', '7y', '8y', '9y', '10y']
TVEC = np.array([1/365, 2/365, 7/365, 1/12, 3/12, 6/12, 9/12] + list(range(1, 11)), float)
PRCT_METHOD = 'hazen'     # = MATLAB prctile's default interpolation


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def datenum_to_datetime(dn):
    dn = np.asarray(dn, float).ravel()
    secs = np.round((dn - 719529.0) * 86400.0)          # 719529 = datenum(1970,1,1)
    return pd.DatetimeIndex(pd.to_datetime(secs, unit='s'))


def load_inputs(ois_csv='ois_mp1.csv', meetings_csv='ecb_meetings.csv',
                cal_mat='calibrated_model_py.mat'):
    ois = pd.read_csv(ois_csv, parse_dates=['Date'])
    OISZCMP1 = pd.Series(ois['mid'].to_numpy(float), index=pd.DatetimeIndex(ois['Date']))
    BCE_meetings = pd.DatetimeIndex(pd.read_csv(meetings_csv, parse_dates=['Date'])['Date'])

    m = loadmat(cal_mat)
    sc = lambda k: float(np.squeeze(m[k]))
    cal = dict(
        k_xi=sc('k_xi'), k_theta=sc('k_theta'), theta_bar=sc('theta_bar'),
        sig_xi=sc('sig_xi'), sig_theta=sc('sig_theta'), rho=sc('rho'),
        State=np.asarray(m['State'], float),
        Z=np.asarray(m['Z'], float),
        d=np.asarray(m['d'], float),
        yEster=np.asarray(m['yEster'], float),
        t_y=datenum_to_datetime(m['t_y_num']),
        t_J=datenum_to_datetime(m['t_J_num']),
    )
    return OISZCMP1, BCE_meetings, cal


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


# --------------------------------------------------------------------------
# model: E_t[ Delta_h y(t, T) | Delta_h F_t ]
# --------------------------------------------------------------------------
def EYgivenDeltaF2(a, T1, h, X_t, K, barX, Sigma_X, Z, DZ, DA, DeltaF):
    n = len(a)
    I = np.eye(n)
    S = Sigma_X @ Sigma_X.T
    Lambda_h = expm(-K * h)
    mu_h = (I - Lambda_h) @ barX

    def integrand(u):
        L = expm(-K * u)
        return L @ S @ L.T
    Q_h, _ = quad_vec(integrand, 0.0, h, epsrel=1e-10, epsabs=1e-12)

    b = expm(-K * (T1 - h)).T @ a
    beta = (Z @ Q_h @ b) / (b @ Q_h @ b)                          # slope
    EDY = DA + DZ @ X_t + Z @ ((Lambda_h - I) @ X_t + mu_h)       # unconditional E[dy]
    EDY_cond = EDY + beta * DeltaF                                # E[dy | dF]
    return EDY_cond, EDY, beta


def sensitivity_fun2(t_0, Delta_F, h_shift, cal):
    """3F model. Delta_F in decimal (1e-4 * bps). Returns dict(Ey, alpha, beta) in decimal."""
    t_y = cal['t_y']
    hits = np.flatnonzero(t_y == t_0)
    if hits.size == 0 or hits[0] + h_shift >= len(t_y):
        print(f'Errore nelle date! {t_0}')
        return None
    ind1 = hits[0]
    ind2 = ind1 + h_shift
    h = (t_y[ind2] - t_0).total_seconds() / 86400.0 / DAYS_PER_YEAR

    t_J = cal['t_J']
    T1 = t_J[t_J > t_0].min()                                     # first scheduled jump
    tau_J = (T1 - t_0).total_seconds() / 86400.0 / DAYS_PER_YEAR

    k_xi, k_theta = cal['k_xi'], cal['k_theta']
    theta_bar, rho = cal['theta_bar'], cal['rho']
    sig_xi, sig_theta = cal['sig_xi'], cal['sig_theta']

    K = np.array([[k_xi, -k_xi], [0.0, k_theta]])
    barX = np.array([theta_bar, theta_bar])
    Sigma_X = np.array([[sig_xi, 0.0],
                        [rho * sig_theta, np.sqrt(1 - rho**2) * sig_theta]])

    X_t = cal['State'][0:2, ind1]
    Z1 = cal['Z'][0:17, 0:2, ind1]
    Z2 = cal['Z'][0:17, 0:2, ind2]
    A1 = cal['d'][0:17, ind1]
    A2 = cal['d'][0:17, ind2]

    a = np.array([1.0, 0.0])
    DZ = Z2 - Z1
    DA = A2 - A1

    EY, alpha, beta = EYgivenDeltaF2(a, tau_J, h, X_t, K, barX, Sigma_X, Z2, DZ, DA, Delta_F)
    return dict(Ey=EY, alpha=alpha, beta=beta)


# --------------------------------------------------------------------------
# data handling
# --------------------------------------------------------------------------
def clean(delta, BCE_meetings, time_interval=(-1, 6)):
    """Drop rows whose date is in [meeting + lo days, meeting + hi days] for any meeting."""
    lo, hi = time_interval
    dates = delta.index
    drop = np.zeros(len(dates), bool)
    for m in BCE_meetings:
        drop |= (dates >= m + pd.Timedelta(days=lo)) & (dates <= m + pd.Timedelta(days=hi))
    return delta[~drop]


def build_deltas(OISZCMP1, BCE_meetings, cal, time_interval=(-1, 6)):
    # OIS over next MP, in bps; diff BEFORE dropping NaNs (as in MATLAB)
    Delta_OIS = pd.Series(1e2 * np.diff(OISZCMP1.to_numpy()), index=OISZCMP1.index[1:])
    Delta_OIS = Delta_OIS[~np.isnan(Delta_OIS.to_numpy())]
    Delta_OIS = clean(Delta_OIS, BCE_meetings, time_interval)

    # Ester zero yields, in bps
    Delta_Ester = pd.DataFrame(1e4 * np.diff(cal['yEster'], axis=0),
                               index=cal['t_y'][1:], columns=MATURITIES)
    Delta_Ester = clean(Delta_Ester, BCE_meetings, time_interval)
    return Delta_OIS, Delta_Ester


def large_moves(Delta_OIS, pct_d=5, pct_u=95):
    x = Delta_OIS.to_numpy()
    Y_d = np.percentile(x, pct_d, method=PRCT_METHOD)
    Y_u = np.percentile(x, pct_u, method=PRCT_METHOD)
    DJ_d = Delta_OIS[x < Y_d]     # negative surprises
    DJ_u = Delta_OIS[x > Y_u]     # positive surprises
    return DJ_d, DJ_u


def compute_Delta(Delta_Ester, DJ, h_shift, cal, timing='lagged'):
    """
    timing='matlab': model evaluated at t_0 = large-move date (exactly as the MATLAB code).
                     Observed change is y(t_0) - y(t_0 - 1); the model change is
                     E[y(t_0 + h_shift) - y(t_0)], using the state filtered at t_0.
    timing='lagged': model evaluated at the previous t_y date, so model and observed
                     changes cover the same interval (diagnostic, see notes).
    """
    N = len(DJ)
    Deltay = dict(y=np.full((N, 17), np.nan), date=DJ.index)
    hat = dict(y=np.full((N, 17), np.nan), alpha=np.full((N, 17), np.nan),
               beta=np.full((N, 17), np.nan), date=DJ.index)
    t_y = cal['t_y']
    for i, (date, F1) in enumerate(DJ.items()):
        if date not in Delta_Ester.index:
            continue
        Deltay['y'][i] = Delta_Ester.loc[date].to_numpy()
        t_0 = date
        if timing == 'lagged':
            pos = np.flatnonzero(t_y == date)[0]
            t_0 = t_y[pos - 1]
        out = sensitivity_fun2(t_0, 1e-4 * F1, h_shift, cal)
        if out is None:
            continue
        hat['y'][i] = 1e4 * out['Ey']           # Ey = alpha + beta * dF
        hat['alpha'][i] = out['alpha']
        hat['beta'][i] = out['beta']
    hat['res'] = Deltay['y'] - hat['y']         # in bps
    return Deltay, hat


def regress(y, X):
    """MATLAB regress: OLS with 95% CIs, rows with NaN dropped."""
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    y, X = y[ok], X[ok]
    n, p = X.shape
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / (n - p)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    tc = stats.t.ppf(0.975, n - p)
    return b, np.column_stack([b - tc * se, b + tc * se]), r


# --------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------
def run(OISZCMP1, BCE_meetings, cal, time_interval=(-1, 6), h_shift=1,
        pct_d=5, pct_u=95, timing='matlab', verbose=True):
    Delta_OIS, Delta_Ester = build_deltas(OISZCMP1, BCE_meetings, cal, time_interval)
    DJ_d, DJ_u = large_moves(Delta_OIS, pct_d, pct_u)

    Deltay_d, hat_d = compute_Delta(Delta_Ester, DJ_d, h_shift, cal, timing)
    Deltay_u, hat_u = compute_Delta(Delta_Ester, DJ_u, h_shift, cal, timing)

    # TABLE 1: rows = MP surprise, 1m, 1y, 10y; cols = 5,25,50,75,95 pct
    p = [5, 25, 50, 75, 95]
    Yall = np.vstack([Deltay_d['y'], Deltay_u['y']])
    PCT_y = np.nanpercentile(Yall, p, axis=0, method=PRCT_METHOD)
    PCT_MP = np.percentile(np.concatenate([DJ_d.to_numpy(), DJ_u.to_numpy()]), p,
                           method=PRCT_METHOD)
    TABLE_PCT = np.column_stack([PCT_MP, PCT_y[:, [3, 7, 16]]]).T
    if verbose:
        print(f'cleaning window {time_interval}: {len(DJ_d)} down / {len(DJ_u)} up dates')
        print('Table 1 (rows: MP, 1m, 1y, 10y)')
        print(pd.DataFrame(TABLE_PCT, index=['MP', '1m', '1y', '10y'],
                           columns=[f'p{q}' for q in p]).round(2))

    # Regression, Equation (1), pooled up + down
    b1 = np.zeros((2, 17)); b1_int = np.zeros((2, 2, 17))
    X = np.concatenate([DJ_d.to_numpy(), DJ_u.to_numpy()])
    X1 = np.column_stack([np.ones_like(X), X])
    for mat in range(17):
        b, ci, _ = regress(Yall[:, mat], X1)
        b1[:, mat] = b; b1_int[:, :, mat] = ci

    res_all = np.vstack([hat_d['res'], hat_u['res']])
    return dict(Delta_OIS=Delta_OIS, Delta_Ester=Delta_Ester, DJ_d=DJ_d, DJ_u=DJ_u,
                Deltay_d=Deltay_d, Deltay_u=Deltay_u, hat_d=hat_d, hat_u=hat_u,
                TABLE_PCT=TABLE_PCT, b1=b1, b1_int=b1_int, res=res_all)


def figure2(R):
    b1, b1_int = R['b1'], R['b1_int']
    # NB: the MATLAB code stacks hat_Deltay_d.beta twice; here down and up are used.
    M_beta_mod = np.nanmean(np.vstack([R['hat_d']['beta'], R['hat_u']['beta']]), axis=0)
    x = np.arange(1, 18)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, b1[1], 'o:', lw=2, label=r'$\beta(\tau)$')
    ax.plot(x, M_beta_mod, '+:', lw=2, label=r'mean$(\beta^{DJTA}(t,\tau))$')
    ax.plot(x, b1_int[1, 0], '.:', lw=2, color='gray', label=r'conf. int. $\beta(\tau)$')
    ax.plot(x, b1_int[1, 1], '.:', lw=2, color='gray')
    ax.set_xticks(x, MATURITIES); ax.set_xlim(1, 17); ax.legend()
    return fig


def figure4(R, ax=None, label=None):
    PCT = np.nanpercentile(R['res'], [5, 25, 50, 75, 95], axis=0, method=PRCT_METHOD)
    x = np.arange(1, 18)
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, PCT.T, '+:', lw=2)
    ax.set_xticks(x, MATURITIES); ax.set_xlim(1, 17); ax.set_ylim(-11, 11)
    ax.set_title(label or 'Error percentiles, DJTA (3F)')
    ax.legend(['p5', 'p25', 'p50', 'p75', 'p95'], ncol=5, fontsize=8)
    return ax.figure, PCT


# --------------------------------------------------------------------------
# diagnostics for "why are my innovations bigger?"
# --------------------------------------------------------------------------
def residual_spread(res):
    p5, p25, p75, p95 = np.nanpercentile(res, [5, 25, 75, 95], axis=0, method=PRCT_METHOD)
    return pd.DataFrame({'p95-p5': p95 - p5, 'IQR': p75 - p25,
                         'RMSE': np.sqrt(np.nanmean(res**2, axis=0)),
                         'N': np.sum(~np.isnan(res), axis=0)}, index=MATURITIES)


def compare_settings(OISZCMP1, BCE_meetings, cal, settings):
    """
    settings: dict name -> kwargs for run(), e.g.
        {'paper [-1,6]': dict(time_interval=(-1, 6)),
         'my cleaning':  dict(time_interval=(-3, 4)),
         'no cleaning':  dict(time_interval=(0, -1)),       # empty window
         'lagged timing':dict(time_interval=(-1, 6), timing='lagged')}
    Prints the RMSE / p95-p5 per maturity for each setting, relative to the first.
    """
    out = {}
    for name, kw in settings.items():
        R = run(OISZCMP1, BCE_meetings, cal, verbose=False, **kw)
        out[name] = residual_spread(R['res'])
        print(f'{name:>16}: {len(R["DJ_d"])} down / {len(R["DJ_u"])} up dates')
    base = next(iter(out))
    rmse = pd.DataFrame({k: v['RMSE'] for k, v in out.items()})
    print('\nRMSE of residuals (bps):'); print(rmse.round(2))
    print(f'\nRMSE relative to "{base}":'); print((rmse.div(rmse[base], axis=0)).round(2))
    return out


if __name__ == '__main__':
    OISZCMP1, BCE_meetings, cal = load_inputs_csv('sensitivity_inputs')  # or load_inputs() for MATLAB exports
    R = run(OISZCMP1, BCE_meetings, cal, time_interval=(-1, 6), h_shift=1)
    figure2(R)
    fig4, PCT = figure4(R)
    print('\nFigure 4 percentiles (rows p5..p95):')
    print(pd.DataFrame(PCT, index=['p5', 'p25', 'p50', 'p75', 'p95'], columns=MATURITIES).round(2))

    compare_settings(OISZCMP1, BCE_meetings, cal, {
        'paper [-1,6]': dict(time_interval=(-1, 6)),
        'comment [-3,4]': dict(time_interval=(-3, 4)),
        'no cleaning': dict(time_interval=(0, -1)),
        'lagged timing': dict(time_interval=(-1, 6), timing='lagged'),
    })
    plt.show()