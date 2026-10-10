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
#a = np.array([1, 0]) #fixed
a = (1, 0)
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
#t is current time date variable (1 dim)
#T (tau in the paper) is the maturity time of the ZC contract Date variabel (1 dim)

def computeYieldLoadings(t, T, t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar):
    ACT360 = 360
    t_J = t_J[(t <= t_J) & (t_J < T)]
    if t_J.size == 0:
        return 0, np.array([0, 0])
    T_tJ = ((T - t_J) / np.timedelta64(1, 'D') / ACT360).tolist()
    diff_tJ = (np.diff(t_J) / np.timedelta64(1, 'D') / ACT360).tolist()
    number_jumps = len(t_J)
    # start of the backward recursion (last jump before T)
    G = 0.5 * omega ** 2 * T_tJ[-1] ** 2
    F1 = -T_tJ[-1] * a[0]
    F2 = -T_tJ[-1] * a[1]
    for i in range(number_jumps - 2, -1, -1):
        Psi1, Psi2, Phi = affine_transform_2f_scalar(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta,
                                                     theta_bar, diff_tJ[i], F1, F2)
        G = 0.5 * omega ** 2 * T_tJ[i] ** 2 + G + Phi
        F1 = -T_tJ[i] * a[0] + Psi1
        F2 = -T_tJ[i] * a[1] + Psi2
    tau = (T - t) / np.timedelta64(1, 'D') / ACT360
    tau0 = (t_J[0] - t) / np.timedelta64(1, 'D') / ACT360
    Psi1_0, Psi2_0, Phi0 = affine_transform_2f_scalar(kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta,
                                                      theta_bar, tau0, F1, F2)
    A = -1/tau * (G + Phi0)
    Z = -1/tau * np.array([Psi1_0, Psi2_0])
    return A, Z

start = time.time()
A, Z = computeYieldLoadings(t, T, t_J, (1,0), omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar)
end = time.time()
print(end-start, A, Z)


##### NOT USED SLOWER RUNTIME #####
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

def computeYieldLoadings_old(t, T, t_J, a, omega, kappa_xi, kappa_theta, rho, sigma_xi, sigma_theta, theta_bar):  #returns A(t, T) and Z(t, T) from paper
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
