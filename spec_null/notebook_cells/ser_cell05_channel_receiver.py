# Matching Receiver Designation
"""
For now, we assume a non-observable environment.
The Sensing part of the signal will only be checked by the PSLR-ISLR metrics.
"""


def isac_receiver(isac_signal):
    
    return OFDM_2.OFDM_demodulate(isac_signal, num_subcarriers)

plt.figure(figsize=(6, 6))

def data_generate (length=num_subcarriers, seed=42):
    np.random.seed(seed)
    bits = np.random.randint(0, 2, length*2)
    QPSK_symbols = QPSK_modulation(bits)

def isac_transimtter (nulled_chirp=s_nulled, QPSK_symbols=QPSK_data, t=t, num=num_subcarriers):
    OFDM_signal = OFDM(QPSK_symbols, t=t, num=num, normalize=True)
    isac_signal = nulled_chirp + OFDM_signal
    return isac_signal


# AWGN Channel
def channel (isac_signal=isac_signal, ofdm_signal=OFDM_signal, SNR_val=0, num=num_subcarriers, alpha=1/2, seed=42):
    #np.random.seed(seed)
    #signal_energy = (1/T) * np.abs(np.trapezoid(ofdm_signal*np.conj(ofdm_signal), x=t)) # energy for signal (num symbols)
    #Es = signal_energy
    Es = (1-alpha)/52 
    
    #Es = np.mean(np.abs(OFDM_signal)**2)
    
    SNR_linear = 10**(SNR_val / 10)
    N0 = Es / SNR_linear
    sigma = np.sqrt(N0*len(isac_signal)/2)
    noise = np.random.normal(0, sigma, size=len(isac_signal)) + 1j*np.random.normal(0, sigma, size=len(isac_signal))
    
    # AWGN channel
    r_t = isac_signal + noise

    return r_t

def receiver (r_t, num=num_subcarriers, T=T, t=t, pilot_idx = [-21, -7, 7, 21], 
                  guard_bottom = 6, guard_top = 5, dc_idx = [0]):
    
    guard_idx = list(range(-32, -32 + guard_bottom)) + list(range(32 - guard_top, 32))
    
    invalid_k = set(guard_idx + dc_idx + pilot_idx)


    t = np.array(t)
    r_t = np.array(r_t)
    #print("mean of r_t = ", abs(np.mean(r_t)))
    z_n = OFDM_demodulate(np.array(r_t), num=num, t=t, T=T) * np.sqrt(num)
    k_indices = np.arange(-num_subcarriers//2, num_subcarriers//2)
 
    z_n_active = [
            symbol for k, symbol in zip(k_indices, z_n)
            if k not in invalid_k
        ]
        
    return np.array(z_n_active)
print(QPSK_data)

received_symbols = receiver(channel(SNR_val=30), t=t, T=T, num=num_subcarriers)

is_different = list(np.abs(QPSK_data - received_symbols) > 0.5)
print("Difference:", is_different)
    
#plt.show()