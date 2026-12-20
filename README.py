'''
This is guide to reading this project, cuz there is a lot of code in it

Calibration.py: Imports and cleans data used for calibration
ESTR_curve.py: builds the implied zero yield curve from OIS swaps. it saves the curve to the project, which is loaded
                using the Calibration.py file
Helper_function: arbitraty functions, used different places

#sub analysis
Forecast_3F: used to forcast yields in the 3F model
Robustness_simulation_study_3f: code for robustness check
Sensitivity_analysis.py: calculates the sensitivity quantiles for both 3F and AFNS model

#state space files
Measurement_eq.py: defines the measurement equation in the 3F model
StateSpaceModel_3F.py: defines the state space, and calibrate
Transition_eq.py: defines the transition equtions for the 3F model
StatespaceModel_AFNS: defines the statespace for the AFNs both the correslated and the independent


'''