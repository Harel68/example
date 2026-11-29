# OFDM signal generation
from OFDM_2 import OFDM, OFDM_demodulate, QPSK_modulation
import OFDM_2

num_subcarriers = 64
num_guards = 11
num_pilots = 4

num_active = num_subcarriers - num_guards - num_pilots -1

bits = np.random.randint(0, 2, num_active*2)
QPSK_data = QPSK_modulation(bits)

alpha_i = 1
alpha_v = 1

OFDM_signal = OFDM(QPSK_data, t=t, num = num_subcarriers, normalize=True)

#ISAC
isac_signal = s_nulled + alpha_i * OFDM_signal # same scale (order of Mag)
vouras_signal = s_lin + alpha_v * OFDM_signal

OFDM_freqs, OFDM_SIG = hlp.spectrum(OFDM_signal, Fs, 2**14)

ISAC_freqs, ISAC_SIGNAL = hlp.spectrum(isac_signal, Fs, 2**14)
VOURAS_freqs, VOURAS_SIGNAL = hlp.spectrum(vouras_signal, Fs, 2**14)

I2 = S_nulled + alpha_i * OFDM_SIG
V2 = S_lin + alpha_v * OFDM_SIG

I2_db = 20*np.log10(np.abs(I2) + 1e-40)
V2_db = 20*np.log10(np.abs(V2) + 1e-40)

S_isac_db = 20*np.log10(np.abs(ISAC_SIGNAL) + 1e-40)
S_isac_norm = 20*np.log10(np.abs(ISAC_SIGNAL)/np.max(np.abs(ISAC_SIGNAL))+1e-40)

S_vouras_db = 20*np.log10(np.abs(VOURAS_SIGNAL) + 1e-40)
S_vouras_norm = 20*np.log10(np.abs(VOURAS_SIGNAL)/np.max(np.abs(VOURAS_SIGNAL))+1e-40)

# plotting results in the frequency domain
plt.figure()
plt.plot(freqs/1e6, S_orig_norm, label='Original LFM', color='blue')
plt.plot(VOURAS_freqs/1e6, S_vouras_norm, label='Vouras Signal', color='red')
plt.plot(ISAC_freqs/1e6, S_isac_norm, label='ISAC Signal', color='green', alpha=0.7)
# plt.plot(freqs/1e6, S_final_norm, label='Final Signal', color='red')
plt.title("Normalized ISAC Power Spectrum [dB]")
plt.xlabel("Frequency [MHz]")
plt.ylabel("Power [dB]")
plt.legend()
plt.grid(True, alpha=0.5)
plt.tight_layout()
plt.savefig("comparasion_spectra_X_ND", dpi=1200)
plt.show()

plt.figure()
plt.plot(freqs/1e6, S_orig_norm, label='Original LFM', color='blue')
#plt.plot(VOURAS_freqs/1e6, V2_db, label='Vouras Signal', color='red')
plt.plot(ISAC_freqs/1e6, I2_db, label='ISAC Signal', color='green', alpha=0.8)
# plt.plot(freqs/1e6, S_final_norm, label='Final Signal', color='red')
plt.title("ISAC Signal Spectrum vs Original LFM")
plt.xlabel("Frequency [MHz]")
plt.ylabel("Magnitude [dB]")
plt.legend()
plt.grid(True, alpha=0.5)
plt.tight_layout()
plt.show()