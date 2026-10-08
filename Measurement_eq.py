import numpy as np
from pyparsing import empty
from scipy.linalg import expm
from Helper_function import Van_loan, unpack_params
import time

#----- Estimated parameters -----
kappa_xi= 1.5096#
kappa_theta = 1.3673
rho = -0.89996
sigma_xi = 4.4006*10**-3
sigma_theta = 3.3302*10**-3
theta = 2.0781*10**-4
omega = 2.0674*10**-3
a = np.array([1, 0]) #fixed
theta_bar = theta
X_bar_1 = X_bar_2 = theta #under Q

#-----arbitrary values for tau and u1,u2-----
tau = 0.5
u1 = 1
u2 = 1

# ------- UNDER Q ------
#y_i=d_i + Z_i * alpha_i + Sigma_i * Varepsilon_i
# d_i= [A(t_i,Tau_1),...,A(t_i,Tau_n)]^T
# Z_i = [Z(t_i,Tau_1),...,Z(t_i,Tau_n), 1,...1 ]
#see notes for more details

# ----- finding psi and phi for the affine transform E_t[exp(u.TX_{t+tau})] = exp(Psi(tau,u) + Phi.T(tau,u) X_t) -----

#tau is this case is time to maturity
def affine_transform_2f_vanloan(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, X_bar_1, X_bar_2, tau, u1,u2):
    K, X_bar, Sigma = unpack_params((kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, X_bar_1, X_bar_2)) #X_bar is under P here
    u = np.array([u1, u2])
    A_d, V = Van_loan(tau, K, Sigma) # A_d=expm(-K*tau), V=integral from 0 to tau of expm(-K*s)@Sigma@Sigma.T@expm(-K.T*s) ds
    Psi = A_d.T@u
    Phi = u.T@( np.identity(2) - A_d)@X_bar + 0.5*u.T@V@u
    return Psi, Phi

def affine_transform_2f(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar, tau, u1,u2):
    A = (u1*kappa_xi)/(kappa_theta-kappa_xi)
    B = u2 - A
    exp_xi = np.exp(-kappa_xi*tau)
    exp_theta = np.exp(-kappa_theta*tau)
    exp_2xi = np.exp(-2 * kappa_xi * tau)  # <-- was exp(-kappa_xi*tau)
    exp_2theta = np.exp(-2 * kappa_theta * tau)
    exp_xi_theta = np.exp(-tau*(kappa_theta+kappa_xi))
    first_int = (1-exp_2xi)/(kappa_xi*4)*((sigma_xi * u1)**2 + (sigma_theta*A)**2 + 2*sigma_xi*sigma_theta*rho*u1*A) + (1-exp_2theta)/(kappa_theta*4)*(sigma_theta*B)**2 + (1-exp_xi_theta)/(kappa_theta+kappa_xi)*(sigma_theta**2*A*B+sigma_theta*sigma_xi*rho*u1*B)
    second_int =  (1-exp_xi)/(kappa_xi)*kappa_theta*theta_bar*A + (1-exp_theta)*theta_bar*B
    Phi = first_int + second_int
    Psi_1 = u1*exp_xi
    Psi_2 = u2*exp_theta + kappa_xi/(kappa_theta-kappa_xi)*u1*(exp_xi-exp_theta)
    Psi = np.array([Psi_1,Psi_2])
    return Psi, Phi

import math
def affine_transform_2f_scalar(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar, tau, u1, u2):
    A = (u1*kappa_xi)/(kappa_theta-kappa_xi)
    B = u2 - A
    exp_xi = math.exp(-kappa_xi*tau)
    exp_theta = math.exp(-kappa_theta*tau)
    exp_2xi = math.exp(-2 * kappa_xi * tau)
    exp_2theta = math.exp(-2 * kappa_theta * tau)
    exp_xi_theta = math.exp(-tau*(kappa_theta+kappa_xi))
    first_int = (1-exp_2xi)/(kappa_xi*4)*((sigma_xi * u1)**2 + (sigma_theta*A)**2 + 2*sigma_xi*sigma_theta*rho*u1*A) + (1-exp_2theta)/(kappa_theta*4)*(sigma_theta*B)**2 + (1-exp_xi_theta)/(kappa_theta+kappa_xi)*(sigma_theta**2*A*B+sigma_theta*sigma_xi*rho*u1*B)
    second_int = (1-exp_xi)/(kappa_xi)*kappa_theta*theta_bar*A + (1-exp_theta)*theta_bar*B
    Phi = first_int + second_int
    Psi_1 = u1*exp_xi
    Psi_2 = u2*exp_theta + kappa_xi/(kappa_theta-kappa_xi)*u1*(exp_xi-exp_theta)
    return Psi_1, Psi_2, Phi

start = time.time()
affine_transform_2f_scalar(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar, tau, 1,1)
end = time.time()
print(end-start, Psi , Phi)

# ----- Using backwards recursion to determine F and G from proposition 1 Angelini et al (2025) -------
#T_J is the jumping time points corresponding to ECB meeting date variable
#t is current time date variable
#T (tau in the paper) is the maturity time of the ZC contract Date variabel

#----example dates ---
#t_J = np.array(["2024-02-01", "2024-04-01", "2024-06-15", "2024-09-01"], dtype='datetime64[D]')
#t = np.datetime64("2024-01-01")
#T = np.datetime64("2024-08-01")
ACT360 = 360 #ACT360


#NOT USED JUST TO CHECK THE FUNCTIONS FROM PROP 1
def G_F(t, T, t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, X_bar_1, X_bar_2):
    ACT360 = 360 #could be included as an input
    t_J = t_J[(t <= t_J) & (t_J < T )]
    if t_J.size == 0:
        return 0, np.array([0, 0])
    else:
        T_tJ = (T-t_J).astype(int)/ACT360
        diff_tJ = np.diff(t_J).astype(int)/ACT360
        number_jumps = len(t_J)
        G = np.zeros(number_jumps)
        F = np.zeros((2, number_jumps))
        #starting the backwards recursion
        G[-1] = 0.5 * omega**2 * (T_tJ[-1]**2)
        F[:, -1] = -T_tJ[-1]*a
        for i in range(number_jumps-2 , -1, -1): #going backwards from the second last jump to the first jump
            Psi, Phi = affine_transform_2f(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar, diff_tJ[i], F[0,i+1], F[1,i+1])
            G[i] = 0.5*omega**2*T_tJ[i]**2 + G[i+1] + Phi
            F[:, i] = -T_tJ[i]*a + Psi
    return G, F

#G, F = G_F(t, T, t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta,theta )

def computeYieldLoadings(t, T, t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar):  #returns A(t, T) and Z(t, T) from paper
    ACT360 = 360  # could be included as an input
    t_J = t_J[(t <= t_J) & (t_J < T)]
    if t_J.size == 0:
        return 0, np.array([0, 0])
    else:
        T_tJ = (np.datetime64(T) - t_J) / np.timedelta64(1, 'D') / ACT360
        diff_tJ = np.diff(t_J) / np.timedelta64(1, 'D') / ACT360
        number_jumps = len(t_J)
        G = np.zeros(number_jumps)
        F = np.zeros((2, number_jumps))
        # starting the backwards recursion
        G[-1] = 0.5 * omega ** 2 * (T_tJ[-1] ** 2)
        F[:, -1] = -T_tJ[-1] * a
        for i in range(number_jumps - 2, -1, -1):  # going backwards from the second last jump to the first jump
            Psi, Phi = affine_transform_2f(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar, diff_tJ[i],
                                           F[0, i + 1], F[1, i + 1])
            G[i] = 0.5 * omega ** 2 * (T_tJ[i] ** 2) + G[i + 1] + Phi
            F[:, i] = -T_tJ[i] * a + Psi
    tau = (T - t) / np.timedelta64(1, 'D') / ACT360
    #Psi0, Phi0 = affine_transform_2f(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar, (t_J[0]-t).days / ACT360,
    #                               F[0, 0], F[1, 0])
    Psi0, Phi0 = affine_transform_2f(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar,
                                     (t_J[0] - t) / np.timedelta64(1, 'D') / ACT360, F[0, 0], F[1, 0])
    A = - 1/tau*(G[0]+Phi0)
    Z = - 1/tau*Psi0.T
    return A,Z

