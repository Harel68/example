import numpy as np

# Loading the file
data = np.load('simulation_results_871.npz')

# Access to the saved parameters
t = data['time']
s_nulled = data['s_nulled']
Fs = data['Fs']
freqs = data['freqs']
S_orig_norm = data['S_orig_norm']
T = data['T']
s_lin = data['s_lin']

print(f"Loaded phasor with shape: {t.shape}")

B = 2e6
