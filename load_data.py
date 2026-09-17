import pandas as pd

#import data from excel file
OISZC = pd.read_excel("data.xlsx", sheet_name="OISZC")
OISZCMP1 = pd.read_excel("data.xlsx", sheet_name="OISZCMP1")
BCE_meetings = pd.read_excel("data.xlsx", sheet_name="BCE_meetings")

#plotting the first column of the OISZC dataframe with column 0 being the x-axsis
import matplotlib.pyplot as plt
plt.plot(OISZC.iloc[:, 0], OISZC.iloc[:, 5])
