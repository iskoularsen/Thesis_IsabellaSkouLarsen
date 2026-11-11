import numpy as np
import pandas as pd
from Helper_function import Van_loan, unpack_params
# ---- zero curve built from par OIS quotes (output of the curve code) ----
curve = pd.ExcelFile("estr_zero_curve.xlsx")
cols = ["ON", "TN", "1W", "1M", "3M", "6M", "9M",
        "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]
Y   = pd.read_excel(curve, sheet_name="Yield",    index_col=0)[cols]   # continuous, days/365
MAT = pd.read_excel(curve, sheet_name="Maturity", index_col=0)[cols]   # maturity dates
tenor_years = pd.read_excel(curve, sheet_name="Tau", index_col=0)[cols]
raw_ECB_meetings = pd.read_excel("data.xlsx", sheet_name="ECB_scheduel")

# keep dates where every yield exists (should be all of them after ffill)
valid = Y.notna().all(axis=1)
Y, MAT , tenor_years = Y[valid], MAT[valid], tenor_years[valid]
N_mat = Y.shape[1]

# ---- maturity matrix and tau: actual dates, one clock ----
t = Y.index.to_series()

####### JUMP DATES #######
t_J = raw_ECB_meetings.iloc[:,1]
future_jumps = t_J.iloc[-1] + pd.to_timedelta(np.round(np.arange(1, 81) * 365.25 / 8), unit='D')
t_J = pd.concat([t_J, pd.Series(future_jumps)], ignore_index=True)

####### numpy versions for the loops #######
t_y_np = t.to_numpy().astype('datetime64[D]')
matZC_Estr_cali_np = MAT.to_numpy().astype('datetime64[D]')
t_J_np = t_J.to_numpy().astype('datetime64[D]')
yEster_cali = Y


###############################################
################### OLD #######################
###############################################

raw_OISZC = pd.read_excel("data.xlsx", sheet_name="OISZC") #complete dataset no missingvalues
#moneypolicy forwards
raw_OISZCMP1 = pd.read_excel("data.xlsx", sheet_name="OISZCMP1")

#ECB metinance period
raw_ECB_meetings = pd.read_excel("data.xlsx", sheet_name="BCE_meetings")

#getting the relevant columns, ON, TN, 1W, 1M, 3M, 6M, 9M, 1Y, 2Y, 3Y, 4Y, 5Y, 6Y, 7Y, 8Y, 9Y, 10Y
ESTRZY = raw_OISZC[['EURESTROISZCONPOINTZEROYIELD', 'EURESTROISZCTNPOINTZEROYIELD',
                    'EURESTROISZC1WPOINTZEROYIELD', 'EURESTROISZC1MPOINTZEROYIELD',
                    'EURESTROISZC3MPOINTZEROYIELD', 'EURESTROISZC6MPOINTZEROYIELD',
                    'EURESTROISZC9MPOINTZEROYIELD', 'EURESTROISZC1YPOINTZEROYIELD',
                    'EURESTROISZC2YPOINTZEROYIELD', 'EURESTROISZC3YPOINTZEROYIELD',
                    'EURESTROISZC4YPOINTZEROYIELD', 'EURESTROISZC5YPOINTZEROYIELD',
                    'EURESTROISZC6YPOINTZEROYIELD', 'EURESTROISZC7YPOINTZEROYIELD',
                    'EURESTROISZC8YPOINTZEROYIELD', 'EURESTROISZC9YPOINTZEROYIELD',
                    'EURESTROISZC10YPOINTZEROYIELD']]/100 #convert to decimal

N_mat= ESTRZY.shape[1]  #number of maturities

#configure maturities each row contains the maturities for each ESTRZY observation
t = raw_OISZC['Date']
matZC = pd.DataFrame( np.nan, index=t.index, columns=range(N_mat), dtype='datetime64[ns]')
matZC[0] = t + pd.Timedelta(days=1) #1 day
matZC[1] = t + pd.Timedelta(days=2) #2 days
matZC[2] = t + pd.Timedelta(days=7) #1 week
m_shift = [1, 3, 6, 9] # 1M, 3M, 6M, 9M
for i, m in enumerate(m_shift):
    matZC[3 + i] = t + pd.DateOffset(months=m) #uses EOM convention something seems off about the daycount convention
y_shift = range(1, 11) #
for i, y in enumerate(y_shift):
    matZC[7 + i] = t + pd.DateOffset(years=y)

ACT360 = 360
tenor_days = matZC.sub(t, axis=0) / pd.Timedelta(days=1)
tenor_years = tenor_days / ACT360

##### USER INPUT #######
#estimation window
t0 = 0
t_end = len(t) #last number of observations to use for estimation
#######################


# All observed maturities in the esimation window
mat_Estr = tenor_years.iloc[t0:t_end, 0:N_mat]
matZC_Estr = ESTRZY.iloc[t0:t_end, 0:N_mat]
y_Ester = np.log(1 + ESTRZY.iloc[t0:t_end, 0:N_mat]) #get the continuously compounded yields from the simple yields
N_mat_ESTR_call = y_Ester.shape[1]
##### USER INPUT #######
#maturites used to calibrate the model
mat_cali_start = 0
mat_cali_end = N_mat
########################

#all maturities used to calibrate the model
mat_Estr_cali = tenor_years.iloc[t0:t_end, mat_cali_start:mat_cali_end]
matZC_Estr_cali = matZC.iloc[t0:t_end, mat_cali_start:mat_cali_end]
yEster_cali = np.log(1 + ESTRZY.iloc[t0:t_end, mat_cali_start:mat_cali_end])


#the actual dates
t_y = raw_OISZC['Date'].iloc[t0:t_end]

####### JUMPING DATES #######
t_J = raw_ECB_meetings['BCE_meetings'] + pd.Timedelta(days=6)
# Extrapolate further meetings every 42 days, 80 more times
future_jumps = t_J.iloc[-1] + pd.to_timedelta(range(42, 42 * 80 + 1, 42), unit='D')
t_J = pd.concat([t_J, pd.Series(future_jumps)], ignore_index=True)

####### Convert dates to numpy (much faster than pandas in loops) #######
t_y_np = t_y.to_numpy().astype('datetime64[D]')
matZC_Estr_cali_np = matZC_Estr_cali.to_numpy().astype('datetime64[D]')
t_J_np = t_J.to_numpy().astype('datetime64[D]')