"""
Fig. 10 - delay RMSE vs SNR of the transmitted (unfiltered) waveforms.

    python experiments/sensing.py --mode wideband --waveform results/reference/simulation_results_1259.npz
    python experiments/sensing.py --mode wideband --waveform results/reference/simulation_results_871.npz
    python figures/make_fig10.py

Reads the CSVs written by experiments/sensing.py (append-only; the last row per signal and SNR is used).
Chirp and linearized curves are taken from the A file.
"""
import argparse
import csv
import os

from _common import GENERATED, ieee_style, out

ap = argparse.ArgumentParser()
ap.add_argument("--a", default=os.path.join(GENERATED, "RMSE_1259_wideband.csv"))
ap.add_argument("--b", default=os.path.join(GENERATED, "RMSE_871_wideband.csv"))
args = ap.parse_args()
import matplotlib.pyplot as plt
ieee_style()


def read(path):
    d = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            d.setdefault(r["Signal"], {})[float(r["SNR_dB"])] = float(r["RMSE_m"])
    return {k: sorted(v.items()) for k, v in d.items()}


A, Bf = read(args.a), read(args.b)
fig, ax = plt.subplots()
for lab, pts, c, ls in [("Base Chirp", A["Ideal LFM Chirp"], "tab:blue", "-"),
                        ("Linearized Solution", A["Vouras Signal"], "black", "--"),
                        ("Proposed A", A["ISAC Signal"], "green", "-"),
                        ("Proposed B", Bf["ISAC Signal"], "red", "-")]:
    x, y = zip(*pts); ax.semilogy(x, y, color=c, ls=ls, lw=0.8, label=lab)
ax.set(xlabel=r"SNR [dB]", ylabel="RMSE [m]"); ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend(loc="upper right", fontsize=6); fig.tight_layout(); fig.savefig(out("fig10_rmse.png"), bbox_inches="tight")
print("wrote fig10_rmse.png in results/generated/")
