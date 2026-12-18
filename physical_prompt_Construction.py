import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
path = os.getcwd()

def input_sentence(Uocv, R0, R1, R2, C1, C2,
                   material='NCA-NMC', rated_capacity='2.5Ah',
                   charge_rate='0.5C', temperature='25℃'):
    out = (f"[Battery Domain Information]: For 18650 battery, its positive electrode material is {material}, its rated capacity is {rated_capacity}, its charging rate is {charge_rate}, and the operating temperature is {temperature}.\n"
           f"[Electrochemical Physical Knowledge]: The equivalent circuit model (ECM) contains open-circuit voltage Uocv, ohmic resistance R0, two polarization resistances R1, R2 and two polarization capacitances C1, C2. As cycling degradation proceeds, three main aging mechanisms dominate cell performance decay: SEI film thickening, electrolyte decomposition, and loss of active electrode materials. These aging phenomena jointly cause growth of ohmic resistance R0 and polarization resistances R1, R2, while open-circuit voltage Uocv and polarization capacitances C1, C2 gradually decline.\n"
           f"[Measured ECM Parameters]: Measured open-circuit voltage Uocv is {Uocv:.3f}V, ohmic internal resistance R0 is {R0:.3f}Ω, polarization resistance R1 is {R1:.3f}Ω, R2 is {R2:.3f}Ω, polarization capacitance C1 is {C1:.3f}F, C2 is {C2:.3f}F.\n"
           f"[Task description]: Predict the current SOH based on the ECM physical knowledge, measured ECM values and the extracted aging features.")
    
    return out


# Read data and generate prompts
def generate_prompts_from_file(input_file, output_file):
    with open(input_file, 'r') as f:
        lines = f.readlines()

    prompts = []
    for line in lines:
        line = line.strip()
        if not line:  
            continue

        values = line.split(',')
        if len(values) != 6:
            print(f"Warning: {line}")
            continue

        Uocv, R0, R1, R2, C1, C2 = [float(v.strip()) for v in values]

        prompt = input_sentence(Uocv, R0, R1, R2, C1, C2)
        prompts.append(prompt)
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with open(output_file, 'w', encoding='utf-8') as f:
        for i, prompt in enumerate(prompts):
            f.write(prompt)
            f.write('\n')
            if i < len(prompts) - 1:
                f.write('\n')  

    print(f"Successfully generated {len(prompts)} prompts")
    print(f"Output file: {output_file}")

############# Tongji NCA ##################

# Batch process CY25-025_1-#{2,3,4,5} files
for i in range(2, 6):
    input_file = f'Side_adapter_SOH/TONGJI_NCA/CY25-025_1-#{i}_x_ECM_normalized.txt'
    output_file = f'Prompt_ECM/TONGJI_NCA/CY25-025_1-#{i}_x_ECM.txt'
    generate_prompts_from_file(input_file, output_file)

