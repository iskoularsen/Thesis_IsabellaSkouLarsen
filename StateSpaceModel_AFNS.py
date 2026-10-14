import numpy as np
from Helper_function import Van_loan

#Paramenter values, indep: 11, corr: 20
N_PARAMS_AFNS = {"independent": 11, "correlated": 20}

def unpack_params_AFNS(param_NS, Modeltype):
    if Modeltype not in N_PARAMS_AFNS:
        raise ValueError(f"Unknown Modeltype: {Modeltype!r}")
    param_NS = np.asarray(param_NS, dtype=float).ravel()
    if param_NS.size != N_PARAMS_AFNS[Modeltype]:
        raise ValueError(f"{Modeltype}: expected {N_PARAMS_AFNS[Modeltype]} params, got {param_NS.size}")

    lamda_NS = np.exp(param_NS[0])

    if Modeltype == "independent":
        KP_NS = np.diag(np.exp(param_NS[1:4]))
        thetaP_NS = param_NS[4:7]
        Sigma_NS = np.diag(np.exp(param_NS[7:10]))
    else:
        KP_NS = param_NS[1:10].reshape(3, 3)
        thetaP_NS = param_NS[10:13]
        Sigma_NS = np.array([[np.exp(param_NS[13]), 0.0,                  0.0],
                             [param_NS[14],         np.exp(param_NS[15]), 0.0],
                             [param_NS[16],         param_NS[17],         np.exp(param_NS[18])]])

    Sigma_xi_NS = np.exp(param_NS[-1])

    return lamda_NS, KP_NS, thetaP_NS, Sigma_NS, Sigma_xi_NS

def NS_trans_loadings(KP_NS,Sigma_NS, thetaP_NS, dt):
    Lambda_NS, Q_NS = Van_loan(dt, KP_NS, Sigma_NS)
    mu_NS = (np.identity(3)-Lambda_NS) @ thetaP_NS
    return  Lambda_NS, Q_NS, mu_NS

def AFNS_adj_term(lamda_NS, Sigma_NS, tau):
    SS = Sigma_NS @ Sigma_NS.T
    A , B , C = SS[0,0], SS[1,1], SS[2,2]
    D , E , F = SS[0, 1], SS[0, 2], SS[1, 2]

    exp1 = np.exp(-lamda_NS * tau)
    exp2 = np.exp(-2 * lamda_NS * tau)
    exp1_frac = (1-exp1) / lamda_NS
    exp2_frac = (1-exp2) / lamda_NS

    I_1 = A*tau**2/6
    I_2 = B * (1/(2*lamda_NS**2) - exp1_frac/lamda_NS**3 + exp2_frac/(4*lamda_NS**3))
    I_3 = C * (1/(2*lamda_NS**2) + exp1/lamda_NS**2 - tau*exp2/(4*lamda_NS) - 3*exp2/(4*lamda_NS**2) - 2*exp1_frac/lamda_NS**3 + 5*exp2_frac/(8*lamda_NS**3))
    I_4 = D * (tau/(2*lamda_NS) + exp1/lamda_NS**2 - exp1_frac/lamda_NS**3)
    I_5 = E * (3*exp1/lamda_NS**2 + tau/(2*lamda_NS) + tau*exp1/lamda_NS - 2*exp1_frac/lamda_NS**3)
    I_6 = F * ( 1/lamda_NS**2 + exp1/lamda_NS**2 - exp2/(2*lamda_NS**2) - 3*exp1_frac/lamda_NS**3 + 3*exp2_frac/(4*lamda_NS**3))

    integral = I_1 + I_2 + I_3 + I_4 + I_5 + I_6

    return integral

def measurementLoadings_AFNS(tau, lamda_NS):

