import scipy
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from scipy import optimize as op
from scipy.optimize import least_squares
from pyswarm import pso


# Parameter initialization
I0 = -0.175

def ECM_2RC(x, Uoc, R1, R2, C1, C2):
    return Uoc - I0 * R1 * np.exp(-x/(R1 * C1)) - I0 * R2 * np.exp(-x/(R2 * C2))

def residuals_2RC(params, x, y):
    Uoc, R1, R2, C1, C2 = params
    return y - ECM_2RC(x, Uoc, R1, R2, C1, C2)

def voltage_fit_2RC_for(y, dt=1):
    """
    dt: sampling interval of the relaxation voltage data in seconds (1s for this dataset)
    """
    U0 = y[0]
    y_data = y[0:]
    x_data = np.arange(len(y_data)) * dt

    lower_bound = [4, 0.01, 0.01, 1000, 1000]
    upper_bound = [4.2, 0.5, 0.5, 20000, 50000]

    params, _ = curve_fit(ECM_2RC, x_data, y_data,
                          p0=[4.15, 0.02, 0.05, 4000, 3000], bounds=(lower_bound, upper_bound),maxfev=6000)

    Uoc_estimated, R1_estimated, R2_estimated, C1_estimated, C2_estimated =  params[0], params[1] , params[2] , params[3], params[4]

    R0 = (Uoc_estimated - U0)/I0- R1_estimated - R2_estimated

    # Generate fitted curve data using the fitted parameters
    x_fit = np.linspace(x_data.min(), x_data.max(), 100)
    y_fit = ECM_2RC(x_fit, Uoc_estimated, R1_estimated, R2_estimated, C1_estimated, C2_estimated)
    
    # Plot raw data and fitted curve
    plt.figure(figsize=(10, 6))
    plt.scatter(x_data, y_data, label='Data', alpha=0.5)
    plt.plot(x_fit, y_fit, label='Fitted function', color='red')
    # Add legend
    plt.legend()
    # Add title and axis labels
    plt.title('ECM Model Fitting')
    plt.xlabel('X')
    plt.ylabel('Y')
    # Show plot
    plt.show()

    Uoc_estimated = np.array(Uoc_estimated)
    R1_estimated = np.array(R1_estimated)
    R2_estimated = np.array(R2_estimated)
    C1_estimated = np.array(C1_estimated)
    C2_estimated = np.array(C2_estimated)
    R0 = np.array(R0)

    return Uoc_estimated, R1_estimated, R2_estimated, C1_estimated, C2_estimated, R0
