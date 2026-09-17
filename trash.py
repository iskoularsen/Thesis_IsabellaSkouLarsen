import numpy as np


def A_Obj_2f(tau, kappa_theta, kappa_xi, lamda_xi, lamda_theta, rho,
             sigma_xi, sigma_theta, theta_bar):
    """grad_u Phi(tau, 0) under P  ==  mu(tau) = (I - Lambda(tau)) X_bar_P."""
    t2 = lamda_xi
    t3 = lamda_theta
    t4 = tau * kappa_theta
    t5 = tau * kappa_xi
    t6 = rho ** 2
    t7 = -kappa_xi
    t8 = 1.0 / kappa_theta
    t9 = -t4
    t10 = -t5
    t11 = -t6
    t14 = kappa_theta + t7
    t12 = np.exp(t9)
    t13 = np.exp(t10)
    t15 = t11 + 1.0
    t18 = 1.0 / t14
    t16 = t12 - 1.0
    t17 = t13 - 1.0
    t19 = np.sqrt(t15)
    t20 = t19

    row0 = (-kappa_theta * t17 * t18 * theta_bar + kappa_xi * t16 * t18 * theta_bar
            - (sigma_xi * t2 * t17) / kappa_xi
            - rho * sigma_theta * t2 * t17 * t18
            - sigma_theta * t3 * t17 * t18 * t20
            + kappa_xi * rho * sigma_theta * t2 * t8 * t16 * t18
            + kappa_xi * sigma_theta * t3 * t8 * t16 * t18 * t20)
    row1 = (-t16 * theta_bar - rho * sigma_theta * t2 * t8 * t16
            - sigma_theta * t3 * t8 * t16 * t20)
    return np.array([row0, row1])


def B_Obj_2f(tau, kappa_theta, kappa_xi):
    """grad_u Psi'(tau, 0) under Q/P  ==  Lambda(tau)' = expm(-K tau)'."""
    t2 = tau * kappa_theta
    t3 = tau * kappa_xi
    t4 = -t2
    t5 = -t3
    t6 = np.exp(t4)      # exp(-tau * kappa_theta)
    t7 = np.exp(t5)      # exp(-tau * kappa_xi)
    C = -(kappa_xi * t6 - kappa_xi * t7) / (kappa_theta - kappa_xi)
    # matches MATLAB reshape([t7,0,C,t6],[2,2]) column-major -> [[t7,0],[C,t6]]
    return np.array([[t7, 0.0],
                      [C,  t6]])


def V_Obj_2f(tau, kappa_theta, kappa_xi, rho, sigma_xi, sigma_theta):
    """Hess_u Phi(tau, 0)  ==  Q(tau) = Var[X_{t+tau} | X_t]."""
    t2 = tau * kappa_theta
    t3 = tau * kappa_xi
    t4 = kappa_theta + kappa_xi
    t5 = kappa_xi ** 2
    t6 = sigma_theta ** 2
    t9 = -kappa_xi
    t10 = 1.0 / kappa_theta
    t7 = t2 * 2.0
    t8 = t3 * 2.0
    t11 = -t2
    t13 = -t3
    t17 = kappa_theta + t9
    t18 = 1.0 / t4
    t12 = -t7
    t14 = -t8
    t21 = 1.0 / t17
    t23 = t11 + t13
    t15 = np.exp(t12)
    t16 = np.exp(t14)
    t22 = t21 ** 2
    t24 = np.exp(t23)
    t19 = t15 - 1.0
    t20 = t16 - 1.0
    t25 = t24 - 1.0
    t26 = rho * sigma_xi * sigma_theta * t18 * t25
    t28 = (kappa_xi * t6 * t10 * t19 * t21) / 2.0
    t30 = t6 * t9 * t18 * t21 * t25
    t27 = -t26
    t31 = t27 + t28 + t30

    V00 = ((sigma_xi ** 2 * t20 * (-1.0 / 2.0)) / kappa_xi
           + kappa_xi * t21 * t26 * 2.0
           - (kappa_xi * t6 * t20 * t22) / 2.0
           - rho * sigma_xi * sigma_theta * t20 * t21
           - (t5 * t6 * t10 * t19 * t22) / 2.0
           + t5 * t6 * t18 * t22 * t25 * 2.0)
    V01 = t31
    V10 = t31
    V11 = t6 * t10 * t19 * (-1.0 / 2.0)
    # matches MATLAB reshape([...],[2,2]) column-major -> [[V00,V10],[V01,V11]]
    return np.array([[V00, V10],
                      [V01, V11]])


if __name__ == "__main__":
    # quick sanity check against Table 1 values (whole-sample estimates)
    A = A_Obj_2f(tau=1/250, kappa_theta=1.3578, kappa_xi=1.5042,
                 lamda_xi=0.00023246, lamda_theta=-0.00016896, rho=-0.89996,
                 sigma_xi=0.0043731, sigma_theta=0.0033399, theta_bar=0.00020136)
    B = B_Obj_2f(tau=1/250, kappa_theta=1.3578, kappa_xi=1.5042)
    V = V_Obj_2f(tau=1/250, kappa_theta=1.3578, kappa_xi=1.5042,
                 rho=-0.89996, sigma_xi=0.0043731, sigma_theta=0.0033399)
    print("A (mu) =", A)
    print("B (Lambda') =\n", B)
    print("V (Q) =\n", V)