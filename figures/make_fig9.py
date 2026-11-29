"""
Fig. 9 - SER vs SNR.

    python figures/make_fig9.py                                     # results/reference/SER_results_r1.csv (paper run)
    python figures/make_fig9.py --csv results/generated/SER_results_r1.csv

Reads the CSV written by the SER cell (blocks starting with an 'SNR' row; each block holds the
proposed waveform, the linearized waveform and the theoretical QPSK curve).
In results/reference/SER_results_r1.csv block 1 is the run with solution A, block 2 with solution B;
for a generated file pass --labels in the order the runs were made (default: A B).
"""
import argparse
import csv
import os

from _common import REFERENCE, ieee_style, out

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=os.path.join(REFERENCE, "SER_results_r1.csv"))
ap.add_argument("--labels", nargs="+", default=["A", "B"])
args = ap.parse_args()
import matplotlib.pyplot as plt
ieee_style()

blocks = []
with open(args.csv, newline="") as fh:
    for row in csv.reader(fh):
        if not row or not any(c.strip() for c in row):
            continue
        if row[0].strip() == "SNR":
            blocks.append([])
        blocks[-1].append([float(v) for v in row[1:]])
snr = blocks[0][0]
fig, ax = plt.subplots()
ax.semilogy(snr, blocks[0][3], "-", color="tab:blue", lw=0.8, label="Theoretical")
ax.semilogy(snr, blocks[0][2], "s--", color="black", lw=0.8, ms=3, label="Linearized Solution")
for (lab, blk), (c, m) in zip(zip(args.labels, blocks), [("green", "o"), ("red", "^")]):
    ax.semilogy(blk[0], [v if v > 0 else float("nan") for v in blk[1]], m + "-", color=c, lw=0.8, ms=3, label=f"Proposed {lab}")
ax.set(xlabel="SNR [dB]", ylabel="SER"); ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend(loc="lower left", fontsize=6); fig.tight_layout(); fig.savefig(out("fig9_ser.png"), bbox_inches="tight")
print("wrote fig9_ser.png in results/generated/")
