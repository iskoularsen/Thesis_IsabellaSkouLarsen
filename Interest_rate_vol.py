import numpy as np
import pandas as pd

raw_OISZC = pd.read_excel("data.xlsx", sheet_name="OISZC")

Rates = raw_OISZC[['EURESTROISZCONPOINTZEROYIELD', 'EURESTROISZCTNPOINTZEROYIELD',
                    'EURESTROISZC1WPOINTZEROYIELD', 'EURESTROISZC1MPOINTZEROYIELD',
                    'EURESTROISZC3MPOINTZEROYIELD', 'EURESTROISZC6MPOINTZEROYIELD',
                    'EURESTROISZC9MPOINTZEROYIELD', 'EURESTROISZC1YPOINTZEROYIELD',
                    'EURESTROISZC2YPOINTZEROYIELD', 'EURESTROISZC3YPOINTZEROYIELD',
                    'EURESTROISZC4YPOINTZEROYIELD', 'EURESTROISZC5YPOINTZEROYIELD',
                    'EURESTROISZC6YPOINTZEROYIELD', 'EURESTROISZC7YPOINTZEROYIELD',
                    'EURESTROISZC8YPOINTZEROYIELD', 'EURESTROISZC9YPOINTZEROYIELD',
                    'EURESTROISZC10YPOINTZEROYIELD']]/100 #convert to decimal

y_rates = np.log(1 + Rates)
y_rates.index = pd.to_datetime(raw_OISZC['Date'])
y_rates = y_rates.sort_index()

weekly_rates = y_rates.resample("W-FRI").last()
Monthly_rates = y_rates.resample("ME").last()

diff_weekly = weekly_rates.diff(52).dropna()
diff_monthly = Monthly_rates.diff(12).dropna()

afv_weekly = (diff_weekly - diff_weekly.median()).abs()
afv_mothly = (diff_monthly - diff_monthly.median()).abs()

quan_weekly = afv_weekly.quantile([0.90, 0.95, 0.99])
quan_weekly_test = diff_weekly.quantile([0.90, 0.95, 0.99])
quan_mothly = afv_mothly.quantile([0.90, 0.95, 0.99])