"""
Communication Monte Carlo - SER vs SNR (paper Section IV-F, Fig. 9).

    python experiments/ser_monte_carlo.py --waveform results/reference/simulation_results_871.npz
    python experiments/ser_monte_carlo.py --waveform results/reference/simulation_results_1259.npz
    python experiments/ser_monte_carlo.py --waveform ... --snr-max 10      # quick check (~3 min)

Runs ofdm_creation.ipynb cells 0-6 and the SER cell (cell 8) verbatim. The SER cell is set up the way
it was for the paper's r = 1 run: StC_ratio = [1], the linearized (Vouras) lines switched on, and the
output file name. Frames per point are the cell's own: 3e3 (SNR < 10 dB), 5e3 (10 dB), 4e5 (> 10 dB)
for the proposed waveform; the linearized waveform uses 5e3 from 10 dB up.

The cell starts with np.random.seed(42) (legacy NumPy generator, stable across versions), so the
numbers are reproduced bit for bit. With --snr-max the SNR list is cut after that value; because
the run starts at 0 dB, the remaining points are identical to those of a full run.
A full run takes ~45 min per waveform (8.2e5 OFDM frames).

Output: results/generated/SER_results_r1.csv (rows appended, as in the notebook)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spec_null.run_cells import GENERATED, run_cell, set_line                # noqa: E402

SNR_ALL = [0, 2, 4, 6, 8, 10, 12, 14]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--waveform", required=True, help="npz file with s_nulled and s_lin")
    ap.add_argument("--snr-max", type=float, default=14)
    ap.add_argument("--csv", default=os.path.join(GENERATED, "SER_results_r1.csv"))
    args = ap.parse_args()
    wf = os.path.abspath(args.waveform)
    snrs = [s for s in SNR_ALL if s <= args.snr_max]

    g = {}
    run_cell("ser_cell00_imports.py", g)
    run_cell("ser_cell01_style.py", g)
    run_cell("ser_cell02_load.py", g, edits=[("np.load('simulation_results_871.npz')", f"np.load({wf!r})")])
    for c in ("ser_cell03_check_spectra.py", "ser_cell04_ofdm.py", "ser_cell05_channel_receiver.py", "ser_cell06_ser_comp.py"):
        run_cell(c, g, cwd=GENERATED)
    tag = os.path.splitext(os.path.basename(wf))[0]
    run_cell("ser_cell08_ser_loop.py", g, cwd=GENERATED, quiet=False, edits=[
        set_line("SNR", repr(snrs)),
        set_line("StC_ratio", "[1] # Sensing to Communication ratio"),
        ("        #SER_val_vouras = SER_Comp(", "        SER_val_vouras = SER_Comp("),
        ("        #SER_VOURAS[i][v] = SER_val_vouras", "        SER_VOURAS[i][v] = SER_val_vouras"),
        ("        #writer.writerow([f'SER_VOURAS_r={r}'] + SER_VOURAS[i])", "        writer.writerow([f'SER_VOURAS_r={r}'] + SER_VOURAS[i])"),
        ("        #writer.writerow([f'SER_QAM_r={r}'] + SER_QAM[i])", "        writer.writerow([f'SER_QAM_r={r}'] + SER_QAM[i])"),
        ("    csv_filename = 'SER_results_r5.csv'", f"    csv_filename = {os.path.abspath(args.csv)!r}"),
        ('plt.savefig("SER_1259_r5_true")', f'plt.savefig("SER_{tag}_r1")'),
    ])
    print("\nSNR      ", snrs)
    print("SER_ISAC  ", g["SER_ISAC"][0])
    print("SER_VOURAS", g["SER_VOURAS"][0])
    print(f"appended to {args.csv}")


if __name__ == "__main__":
    main()
