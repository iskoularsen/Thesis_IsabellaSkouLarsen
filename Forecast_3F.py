from scipy.optimize import minimize


##### functions needed ####
from StateSpaceModel_3F import (
    StateSpaceModel_3f,
    kalman_filter_loglik,
    neg_loglik,
)

HORIZONS_MONTHS = {
    "1M": 1,
    "6M": 6,
    "1Y": 12,
}


def _fit_and_forecast(params0,t_train,T_train,y_train,t_path,T_path,t_J, maxiter=500):
    objective = lambda p: neg_loglik(p, t_train, T_train, t_J, y_train)
    fit = minimize(
        objective,
        x0=params0,
        method="L-BFGS-B",
        options={"maxiter": maxiter},
    )
    params_hat = fit.x
    # Filter using only the training observations.
    a0, P0, d, Z, Sigma, b, M, Omega = StateSpaceModel_3f(params_hat, t_train, T_train, t_J)
    _, filtered_alpha, *_ = kalman_filter_loglik( y_train, d, Z, Sigma, b, M, Omega, a0, P0)

    # Rebuild transitions and measurement loadings from the forecast
    # origin through the target date. No future yields are used.
    _, _, d_path, Z_path, _, b_path, M_path, _ = StateSpaceModel_3f(params_hat, t_path, T_path, t_J)

    # Start with the state filtered through the forecast origin, then
    # propagate it without measurement updates to the target date.
    state = filtered_alpha[:, -1].copy()
    for step in range(len(t_path) - 1):
        state = M_path[:, :, step] @ state + b_path[:, step]

    # Conditional mean yield curve at the target date.
    forecast = d_path[:, -1] + Z_path[:, :, -1] @ state
    return params_hat, forecast