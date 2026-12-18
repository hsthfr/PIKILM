# Physical information guided lithium-ion batteries degradation estimation based on knowledge-injected large language model

'PI-KILM.py' | Main model code: loads charging aging characteristics and physics-informed prompt, and trains a side adapter-based knowledge injected GPT-2 and a physical information enhancement module for SOH prediction.
'Aging_characteristic_extraction.py' | Extracts aging features from charging current segments (mean, length, slope, entropy)
'ECM_2C.py' | Fits the relaxation voltage data with a 2nd-order RC equivalent circuit model (2RC-ECM) to identify Uoc, R0, R1, R2, C1, and C2.
'physical_prompt_Construction.py' | Combines measured ECM parameters with battery domain information and electrochemical aging mechanisms to build physics-informed prompt texts.
