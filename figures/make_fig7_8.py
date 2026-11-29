"""
Fig. 7 (PSD) and Fig. 8 (matched filter) of the 52-null waveforms: LFM chirp, solutions A and B, linearized.

    python figures/make_fig7_8.py                                  # the paper's waveforms (results/reference)
    python figures/make_fig7_8.py --a results/generated/simulation_results_1259_paper.npz

PSD: 2^14-point FFT, normalised to each waveform's peak. Matched filter: |autocorrelation|,
normalised to its peak, floor -120 dB. (These are the definitions of the article data files
psd_all (2).dat and matched_filter_all (2).dat.)
"""
import argparse
import os

import numpy as np
from _common import REFERENCE, ieee_style, out

ap = argparse.ArgumentParser()
ap.add_argument("--a", default=os.path.join(REFERENCE, "simulation_results_1259.npz"))
ap.add_argument("--b", default=os.path.join(REFERENCE, "simulation_results_871.npz"))
args = ap.parse_args()
import matplotlib.pyplot as plt
ieee_style()

T, B, FS, N, NFFT = 60e-6, 2e6, 10e6, 600, 2 ** 14
t = np.linspace(0, T, N, endpoint=False)
sigs = {"Base Chirp": (np.exp(1j * np.pi * (B / T) * t ** 2), "tab:blue", "-"),
        "Proposed A": (np.load(args.a)["s_nulled"], "green", "-"),
        "Proposed B": (np.load(args.b)["s_nulled"], "red", "-"),
        "Linearized Solution": (np.load(args.b)["s_lin"], "black", "--")}

f = np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / FS)) / 1e6
fig, ax = plt.subplots()
for lab, (s, c, ls) in sigs.items():
    S = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(s, NFFT))) + 1e-15)
    ax.plot(f, S - S.max(), color=c, ls=ls, lw=0.7, label=lab)
ax.set(xlim=(-4, 4), ylim=(-80, 3), xlabel="Frequency [MHz]", ylabel="Magnitude [dB]")
ax.grid(alpha=0.3); ax.legend(loc="lower left", fontsize=6); fig.tight_layout()
fig.savefig(out("fig7_psd_52_nulls.png"), bbox_inches="tight")

lags = np.arange(-N + 1, N) / FS * 1e6
fig, ax = plt.subplots()
for lab, (s, c, ls) in sigs.items():
    r = np.abs(np.correlate(s, s, mode="full"))
    ax.plot(lags, np.maximum(20 * np.log10(r / r.max() + 1e-300), -120), color=c, ls=ls, lw=0.7, label=lab)
ax.set(xlim=(-10, 10), ylim=(-100, 3), xlabel=r"Delay $\tau$ [$\mu$s]", ylabel="Matched Filter Output [dB]")
ax.grid(alpha=0.3); ax.legend(loc="lower left", fontsize=6); fig.tight_layout()
fig.savefig(out("fig8_mf_52_nulls.png"), bbox_inches="tight")
print("wrote fig7_psd_52_nulls.png, fig8_mf_52_nulls.png in results/generated/")
