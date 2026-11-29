"""
Fig. 14 (a)-(c) - ambiguity functions of the LFM chirp, the linearized solution and solution B,
after the receiver filter [0, B].

    python figures/make_fig14.py

Uses bandpass_filter, calculate_ambiguity_function and plot_ambiguity_function from
spec_null/sensing_operation_claude.py (101 Doppler bins over +-50 kHz, shown over +-20 kHz and
+-15 us, -40 dB floor) - the article data file ambiguity_all.dat is reproduced exactly.
"""
import argparse
import os

import numpy as np
from _common import REFERENCE, ieee_style, out

ap = argparse.ArgumentParser()
ap.add_argument("--b", default=os.path.join(REFERENCE, "simulation_results_871.npz"))
args = ap.parse_args()
so = ieee_style()
d = np.load(args.b)
sigs = {"chirp": np.exp(1j * np.pi * (so.B / so.T) * so.t ** 2), "vouras": d["s_lin"], "proposed_B": d["s_nulled"]}
titles = {"chirp": "(a) LFM Chirp", "vouras": "(b) Linearized Solution", "proposed_B": "(c) Proposed B"}
for name, s in sigs.items():
    sf = so.bandpass_filter(s, so.fs, 0, so.B)
    delays, dopplers, af = so.calculate_ambiguity_function(sf, so.fs, max_doppler=50e3)
    so.plot_ambiguity_function(delays, dopplers, af, title=titles[name], save_name=out(f"fig14_ambiguity_{name}.png"))
print("wrote fig14_ambiguity_{chirp,vouras,proposed_B}.png in results/generated/")
