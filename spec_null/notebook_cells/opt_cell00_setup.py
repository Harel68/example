#1
#%matplotlib inline 
#%load_ext autoreload
#%autoreload 2

import torch
import torch.fft
import numpy as np
import matplotlib.pyplot as plt
import helper_functions as hlp
from OFDM_2 import OFDM_freqs

# torch.manual_seed(42)
torch.set_default_dtype(torch.float64)


T = 60e-6           
B = 2e6             
Fs = 5 * B          
N = int(np.round(T * Fs)) 

N_fft = 2**14


t_np = np.linspace(0, T, N, endpoint=False)
t = torch.tensor(t_np, dtype=torch.float64)

t_norm = t / torch.max(t)

b_slope = B/T
psi = 2 * np.pi * (b_slope/2) * t**2
a = 1
s_base = a * torch.complex(torch.cos(psi), torch.sin(psi))
s_base_np = np.array(s_base)

 
# Nulls real frequencies for N_FFT = 2**14

#null_targets = []
nulls = []
#for i in np.arange(52):
#    null_targets.append(0.1e6+i*0.05e6)
## null_targets = OFDM_freqs(64, T=T, only_active=True)
#nulls = []

#for f_val in null_targets:
#    df = Fs / N_fft
#    bin_idx = int(np.round(f_val / df))
#    nulls.append(bin_idx * df)
##################################################################
from OFDM_2 import OFDM_freqs

# OFDM frequencies
nulls = OFDM_freqs(64, T=T, only_active=True)


null_freqs = nulls
print(len(nulls))





print(f"Targets defined at: {[f/1e6 for f in null_freqs]} MHz")


# Steering Matrix
steering_vectors = []
for f in null_freqs:
    w = 2 * np.pi * f
    vec = torch.complex(torch.cos(w * t), -torch.sin(w * t))
    steering_vectors.append(vec)

steering_matrix = torch.stack(steering_vectors)


z = torch.tensor(hlp.build_z(a,psi,t,null_freqs))
