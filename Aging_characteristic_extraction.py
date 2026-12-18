import pandas as pd
from scipy.io import loadmat
import sklearn
from joblib import dump
import numpy as np
import torch
import os
path = os.getcwd()
from pathlib import Path

###################################### Extract aging features from TONGJI_DATASETS #########################################
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

# Calculate Shannon entropy (Eq. (4)): H_x = -sum(p_i * log(p_i)),
# where p_i is the normalized value of the charging current segment
def shannon_entropy(data):
    data = np.asarray(data, dtype=float)
    total = data.sum()
    if total <= 0:
        return 0
    p = data[data > 0] / total
    if len(p) == 0:
        return 0
    return -np.sum(p * np.log(p))

def min_max_normalize(data):
    data = np.array(data)
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val - min_val == 0:
        return np.zeros_like(data)
    return (data - min_val) / (max_val - min_val)

Data = pd.read_pickle('Tongji_datasets/Processed_data/Dataset_3_NCM_NCA_battery.pkl')

start_color = (0.1, 0.1, 0.5)
end_color = (0.7, 0.7, 1.0)


for i in range(1, 4):
    battery_name = f"CY25-05_4-#{i}"
    data = Data[Data['battery_num']==battery_name]

    indices = np.where(data['Capacity'] < 2000)[0]

    if len(indices) > 0:
        first_capacity_08 = indices[0]
        data = data[:first_capacity_08]
    else:
        data = data

    charging_current = data['Charging_current']
    capacity = data["Capacity"]/2500

    data_x_prompt = []
    data_y_prompt = []
    ECM_x_data = []
    Charging_mean = []
    Charging_length = []
    Charging_slope = []
    Charging_entropy = []
    Charging_std = []
    data_y_label = []

    for j in range(len(charging_current)):
        current_curve = charging_current.iloc[j]
        current_curve = np.array(current_curve)/1000

        soh_label = capacity.iloc[j]

        first_01 = np.argmax(current_curve < 0.375)
        filtered_data = current_curve[first_01:]

        charging_length = filtered_data.shape[0]
        mean_data = np.mean(filtered_data)
        time_index = np.arange(len(filtered_data))
        slope, _ = np.polyfit(time_index, filtered_data, 1)
        std = np.std(filtered_data)
        entropy = shannon_entropy(filtered_data)

        Charging_mean.append(mean_data)
        Charging_length.append(charging_length)
        Charging_slope.append(slope)
        Charging_std.append(std)
        Charging_entropy.append(entropy)

        data_y_label.append(soh_label)

    Charging_mean = min_max_normalize(Charging_mean)
    Charging_length = min_max_normalize(Charging_length)
    Charging_slope = min_max_normalize(Charging_slope)
    Charging_entropy = min_max_normalize(Charging_entropy)
    data_y_label = np.array(data_y_label)

    result = np.column_stack((Charging_mean, Charging_length, Charging_slope, Charging_entropy,data_y_label))
    df = pd.DataFrame(result, columns=['Charging_mean', 'Charging_length', 'Charging_slope', 'Charging_entropy', 'SOH'])
    df.to_csv(f'Charge_dataset/NCA-NCM/CY25-05_4-#{i}_x.csv', index=False)
