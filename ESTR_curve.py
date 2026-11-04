import numpy as np
import pandas as pd
from datetime import date, timedelta
from dateutil.easter import easter
from dateutil.relativedelta import relativedelta
from scipy.optimize import brentq


##### DEFINING DAYCOUNT CONVENTIONS #########
PAY_LAG = 1                      # business days from accrual end to payment
DAY_BASIS = 365.0                # tau = calendar days / DAY_BASIS, used for every yield
ON_LAG = 1                       # 1 = fixing based on transactions t-1 is unknown on t

#ON, TN, 1W, 1M, 3M, 6M, 9M, 1Y, 2Y, 3Y, 4Y, 5Y, 6Y, 7Y, 8Y, 9Y, 10Y
IN = ["ON", "1W", "1M", "3M", "6M", "9M",
       "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]
SWAPS = IN[1:]
OUT = ["ON", "TN", "1W", "1M", "3M", "6M", "9M",
       "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]

#Setting calender and daycount conventions
#closing days: 1/1, 1/5, 25/12,26/12 easter friday and monday
#easter(year) returns easter day, we use Gregorian calendar
#input an arbitrary date, determines if a day is a bankday or not.
# d = pd.Timestamp("2025-04-20").date()

def target_holidays(year):
    e = easter(year)
    return {date(year, 1, 1), e - timedelta(2), e + timedelta(1),
            date(year, 5, 1), date(year, 12, 25), date(year, 12, 26)}

def bankday_check(d):
    return d.weekday() < 5 and d not in target_holidays(d.year)

d = pd.Timestamp("2025-04-21").date()
#input an arbitrary date, adds one day since payment occur one day efter accrual end. if it is not a bankday, get the
# next day untill that is a bank day, and return that day
def return_bankday(d, n):
    while n > 0:
        d += timedelta(1)
        n -= bankday_check(d)
    return d

#modified following rule:  If a payment falls on a non-business day, it rolls forward to the next business day
# if the forward rolls into a new month it rolls backward to the immediately preceding business day instead
def modified_following(d):
    x = d
    while not bankday_check(x):
        x += timedelta(1)
    if x.month != d.month:
        x = d
        while not bankday_check(x):
            x -= timedelta(1)
    return x

#defining maturity of swap. input: Date and Tenor (ON, TN, 1W, 1M,...)
def maturity(t, ten):
    S = return_bankday(t, 2)                 # spot = t + 2 business days
    if ten == "ON":
        return return_bankday(t, 1)          # OverNight
    if ten == "TN":
        return S                             # Tomorrow next (Spot)
    number, time_unit = int(ten[:-1]), ten[-1]
    if time_unit == "W":
        step = timedelta(weeks=number)
    else:
        step = relativedelta(months=number * (12 if time_unit == "Y" else 1))
    return modified_following(S + step)

#defining payment schedule of swap. input: Date and Tenor (1W, 1M, ..., 10Y)
#output: accrual dates [S, T1, ..., Tn] and payment dates [Tp1, ..., Tpn]
def payment_schedule(t, ten):
    S = return_bankday(t, 2)  # spot = start of accrual
    number, time_unit = int(ten[:-1]), ten[-1]

    # swaps up to 1Y have one payment
    # swaps above 1Y have annual payments
    if time_unit == "Y" and number > 1:
        accrual_dates = [S]
        for year in range(1, number + 1):
            accrual_dates.append(maturity(t, f"{year}Y"))
    else:
        accrual_dates = [S, maturity(t, ten)]

    # each period is paid PAY_LAG business days after it ends
    payment_dates = []
    for end_date in accrual_dates[1:]:
        payment_dates.append(return_bankday(end_date, PAY_LAG))
    return accrual_dates, payment_dates

############### IMPORTING DATA AND CLEANING ###########
df = pd.read_excel("ESTR_OIS_data.xlsx", sheet_name="Samlet")
df.iloc[:, 1:] = df.iloc[:, 1:] / 100        # rates (all columns except the first) to decimals
df = df.set_index(df.columns[0])              # first column (the dates) becomes the index
df.index = pd.to_datetime(df.index)
df = df.sort_index()
#onlt target days
df = df[[bankday_check(ts.date()) for ts in df.index]]
# lag val for short rate
df["ESTRON"] = df["ESTRON"].shift(ON_LAG)

# for missing values we roll forward the last known value
df = df.replace(0, np.nan)
df = df.ffill()

#remove oldest row as it has no ESTRON value
df = df.iloc[1:]

#only theses tenors are used in the curve construction
df = df[["ESTRON", "EUR Swap (ESTR) 1W", "EUR Swap (ESTR) 1M", "EUR Swap (ESTR) 3M", "EUR Swap (ESTR) 6M",
         "EUR Swap (ESTR) 9M", "EUR Swap (ESTR) 1Y", "EUR Swap (ESTR) 2Y", "EUR Swap (ESTR) 3Y",
         "EUR Swap (ESTR) 4Y", "EUR Swap (ESTR) 5Y", "EUR Swap (ESTR) 6Y", "EUR Swap (ESTR) 7Y", "EUR Swap (ESTR) 8Y",
         "EUR Swap (ESTR) 9Y", "EUR Swap (ESTR) 10Y"]]
#renaming them
df.columns = ["ON", "1W", "1M", "3M", "6M", "9M", "1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"]

############### CURVE BUILDING ###############
# interpolation. we know lnP is linear
# x:point we want to interpolate, knot_days: known knotes, knot_lnP: known lnP at the knots
def ln_P(x, knot_days, knot_lnP):
    return np.interp(x, knot_days, knot_lnP)


def build_curve(t, quotes):
    knot_days, knot_lnP = [0], [0.0]
    segments = {}

    # 1. ON: deposit from t to t1, closed form
    t1 = return_bankday(t, 1)
    payment1 = (t1 - t).days #first knot
    knot_days.append(payment1) #days
    # lnP = -int-t^T f(t,s)ds = -ln(K/360+1)
    knot_lnP.append(-np.log(1 + quotes["ON"] * payment1 / 360))
    # forward rate f(t,t1) = ln(K/360+1)*365/payment1
    segments["ON"] = (t1, -knot_lnP[-1] / (payment1 / DAY_BASIS))

    for ten in [s for s in SWAPS if s in quotes]: #ON, 1W, 1M, 3M, 6M, 9M, 1Y, 2Y, 3Y, 4Y, 5Y, 6Y, 7Y, 8Y, 9Y, 10Y
        K = quotes[ten]
        accrual_dates, payment_dates = payment_schedule(t, ten)
        x_prev, l_prev = knot_days[-1], knot_lnP[-1]  # last known knot
        x_knot = (payment_dates[-1] - t).days  # new knot: last payment date

        if len(accrual_dates) == 2: #accrual dates hold the start and end of the swap

            # 2. single period: ln P(S) - ln P(T) = ln(1 + K alpha), closed form for f
            x_S = (accrual_dates[0] - t).days
            x_T = (accrual_dates[1] - t).days
            g = np.log(1 + K * (x_T - x_S) / 360)
            if x_S >= x_prev:  # spot lies in the new segment (first swap)
                f = g / ((x_T - x_S) / DAY_BASIS)
            else:  # spot lies in a known segment
                l_S = ln_P(x_S, knot_days, knot_lnP)
                f = (l_prev - l_S + g) / ((x_T - x_prev) / DAY_BASIS)
            knot_days.append(x_knot)
            knot_lnP.append(l_prev - f * (x_knot - x_prev) / DAY_BASIS)

        else:
            # 3. multi period: solve the par condition for f with Brent
            accr_x = np.array([(d - t).days for d in accrual_dates])
            pay_x = np.array([(d - t).days for d in payment_dates])
            alpha = np.diff(accr_x) / 360  # ACT/360 accrual fractions
            knot_days.append(x_knot)
            knot_lnP.append(l_prev)

            def par_gap(f):  # K * annuity - floating leg, as a function of f
                knot_lnP[-1] = l_prev - f * (x_knot - x_prev) / DAY_BASIS
                P_accr = np.exp(ln_P(accr_x, knot_days, knot_lnP))
                P_pay = np.exp(ln_P(pay_x, knot_days, knot_lnP))
                annuity = np.sum(alpha * P_pay)
                floating = np.sum(P_pay * (P_accr[:-1] / P_accr[1:] - 1))
                return K * annuity - floating

            f = brentq(par_gap, -0.5, 0.5, xtol=1e-14) #soling for f wher the par condition is satisfied
            knot_lnP[-1] = l_prev - f * (x_knot - x_prev) / DAY_BASIS

        segments[ten] = (payment_dates[-1], f)
    return knot_days, knot_lnP, segments


############### TESTING ###############
res = {name: {} for name in ["Yield", "DF", "Tau", "Maturity", "Payment", "Forward"]}
for ts, row in df.iterrows():
    t = ts.date()
    quotes = row.dropna().to_dict()
    if "ON" not in quotes:
        print(f"{t}: skipped, no ESTRON fixing")
        continue
    knot_days, knot_lnP, segments = build_curve(t, quotes)


    ## converting to zero rates on the maturity date
    mats = {ten: maturity(t, ten) for ten in OUT}
    x = np.array([(m - t).days for m in mats.values()])
    lnP = ln_P(x, knot_days, knot_lnP)
    lnP[x > knot_days[-1]] = np.nan  # beyond the last quote: no extrapolation
    tau = x / DAY_BASIS
    res["Maturity"][ts] = {ten: pd.Timestamp(m) for ten, m in mats.items()}
    res["Tau"][ts] = dict(zip(OUT, tau))
    res["DF"][ts] = dict(zip(OUT, np.exp(lnP)))
    res["Yield"][ts] = dict(zip(OUT, -lnP / tau))

    # knots (payment dates) and the forward on the segment ending at each knot
    res["Payment"][ts] = {ten: pd.Timestamp(d) for ten, (d, f) in segments.items()}
    res["Forward"][ts] = {ten: f for ten, (d, f) in segments.items()}


with pd.ExcelWriter("estr_zero_curve.xlsx") as w:
    for name, d in res.items():
        out = pd.DataFrame.from_dict(d, orient="index")
        out.index.name = "Date"
        out.to_excel(w, sheet_name=name)
print(f"Written { "estr_zero_curve.xlsx"}: {len(res['Yield'])} trade dates")