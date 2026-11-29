import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate

def configure_ieee_style():
    """Configures matplotlib for IEEE publication standards."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 10,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 6,
        'figure.dpi': 600,
        'savefig.dpi': 600,
        
        'lines.linewidth': 0.6,
        'axes.linewidth': 0.6,
        'grid.linewidth': 0.5,
        'lines.markersize': 3,
        
        'figure.figsize': (3.5, 2.6)
    })

configure_ieee_style()

# --- הגדרת פרמטרים ---
T = 60e-6           
B = 2e6             
Fs = 5 * B          
N = int(np.round(T * Fs)) 

t = np.linspace(0, T, N, endpoint=False)
b_slope = B / T
psi = 2 * np.pi * (b_slope / 2) * t**2
s_base = np.exp(1j * psi)

lags = np.arange(-N + 1, N) / Fs

# --- טעינת הנתונים ---
filename = 'simulation_results_one_null.npz'
data = np.load(filename)

s_Proposed_Method = data['s_nulled']
s_Vouras = data['s_lin']

def calc_mf_db(s):
    mf = correlate(s, s, mode='full')
    return 20 * np.log10(np.abs(mf) + 1e-10)

# ==========================================
# 1. גרף פאזות (Phase Deviation במעלות)
# ==========================================
fig_phase, ax_phase = plt.subplots()

# חישוב הפאזה והמרה למעלות
phase_Vouras = np.rad2deg(np.unwrap(np.angle(s_Vouras / s_base)))
phase_Proposed_Method = np.rad2deg(np.unwrap(np.angle(s_Proposed_Method / s_base)))

ax_phase.plot(t * 1e6, phase_Vouras, label='Vouras', color='black', linestyle='-', zorder=3)
ax_phase.plot(t * 1e6, phase_Proposed_Method, label='Proposed_Method', color='red', linestyle='-', zorder=5)

ax_phase.set_xlabel('Time ($\mu$s)')
ax_phase.set_ylabel('Phase Deviation (degrees)')
ax_phase.grid(True, linestyle=':', alpha=0.6)
ax_phase.legend(loc='best')
fig_phase.tight_layout(pad=0.5)
fig_phase.savefig('fig_phase_one_null.png', format='png', bbox_inches='tight')

# ==========================================
# 2. גרף Matched Filter Output
# ==========================================
fig_mf, ax_mf = plt.subplots()

mf_base = calc_mf_db(s_base)
mf_Vouras = calc_mf_db(s_Vouras)
mf_Proposed_Method = calc_mf_db(s_Proposed_Method)

ax_mf.plot(lags * 1e6, mf_base, label='Base Chirp', color='blue', linestyle='-', zorder=3)
ax_mf.plot(lags * 1e6, mf_Proposed_Method, label='Proposed_Method', color='red', linestyle='-', zorder=4)
ax_mf.plot(lags * 1e6, mf_Vouras, label='Vouras', color='black', linestyle='--', zorder=5)

ax_mf.set_xlabel('Time Delay ($\mu$s)')
ax_mf.set_ylabel('Magnitude (dB)')
ax_mf.grid(True, linestyle=':', alpha=0.6)
ax_mf.set_xlim([-10, 10])
ax_mf.set_ylim([-40, 60])
ax_mf.legend(loc='lower right')
fig_mf.tight_layout(pad=0.5)
fig_mf.savefig('fig_mf_one_null_closeup.png', format='png', bbox_inches='tight')

# ==========================================
# 3. גרף Power Spectral Density (PSD)
# ==========================================
fig_psd, ax_psd = plt.subplots()

# חישוב ציר התדרים (ב-MHz)
freqs = np.fft.fftshift(np.fft.fftfreq(2**14, 1/Fs)) / 1e6

def calc_psd(s):
    # חישוב התמרת פורייה והעברת תדרי האפס לאמצע
    S_f = np.fft.fftshift(np.fft.fft(s, n=2**14))
    # חישוב צפיפות הספק ונירמול
    P = np.abs(S_f)**2
    P_db = 10 * np.log10(P + 1e-10)
    # נרמול הגרף ל-0 dB בשיא
    return P_db - np.max(P_db)

psd_base = calc_psd(s_base)
psd_Proposed_Method = calc_psd(s_Proposed_Method)
psd_Vouras = calc_psd(s_Vouras)

ax_psd.plot(freqs, psd_base, label='Base Chirp', color='blue', linestyle='-', zorder=3)
ax_psd.plot(freqs, psd_Proposed_Method, label='Proposed Method', color='red', linestyle='-', zorder=4)
ax_psd.plot(freqs, psd_Vouras, label='Vouras', color='black', linestyle='--', zorder=5)

ax_psd.set_xlabel('Frequency (MHz)')
ax_psd.set_ylabel('Normalized PSD (dB)')
ax_psd.grid(True, linestyle=':', alpha=0.6)
# הצגת התדרים הרלוונטיים (קצת מעבר לרוחב הפס)
ax_psd.set_xlim([-4,4]) 
ax_psd.set_ylim([-60, 5])
ax_psd.legend(loc='best')
fig_psd.tight_layout(pad=0.5)
fig_psd.savefig('fig_psd_one_null.png', format='png', bbox_inches='tight')

plt.show()