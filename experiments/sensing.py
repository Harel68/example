"""
Sensing evaluation (paper Sections IV-E, IV-G, IV-H, IV-I) with the functions of
spec_null/sensing_operation_claude.py.

    # Fig. 10 - RMSE vs SNR of the transmitted (wideband, unfiltered) waveforms
    python experiments/sensing.py --mode wideband --waveform results/reference/simulation_results_871.npz
    python experiments/sensing.py --mode wideband --waveform results/reference/simulation_results_1259.npz

    # The original script, unchanged: receiver LPF [0, B], Table II LPF columns, ROC, RMSE, ambiguity plots
    python experiments/sensing.py --mode original --waveform results/reference/simulation_results_871.npz

--mode wideband : for chirp, the waveform's s_nulled and its s_lin, runs monte_carlo_roc_rmse over
                  SNR_SWEEP_DB (100 points, -18 ... -4 dB) WITHOUT the receiver filter, then writes the
                  rows with append_rmse_to_csv. This is what the paper's Fig. 10 shows
                  (article data: RMSE_all_wideband_new.dat). The original script always filters.
--mode original : sets FILENAME / RMSE_CSV_FILENAME / N_TRIALS_SWEEP in the module and calls its main().
--trials        : Monte-Carlo trials per SNR point (paper: 1 000 000, ~4.4 h per waveform file in either
                  mode - 3 signals x 100 SNR points; 20 000 gives a quick look in ~5 min).

Output: results/generated/RMSE_<tag>_<mode>.csv and the script's PNG files.
"""
import argparse
import importlib.util
import io
import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spec_null.run_cells import GENERATED, HERE                               # noqa: E402


def load_sensing_module():
    spec = importlib.util.spec_from_file_location("sensing_operation_claude",
                                                  os.path.join(HERE, "sensing_operation_claude.py"))
    so = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(so)
    return so


def wideband(so, wf, trials, csv_path, quiet):
    import numpy as np
    k = so.B / so.T
    signals = {"Ideal LFM Chirp": np.exp(1j * np.pi * k * so.t ** 2)}
    with np.load(wf) as d:
        signals["ISAC Signal"] = d["s_nulled"]
        signals["Vouras Signal"] = d["s_lin"]
    signals = {n: s / np.sqrt(np.mean(np.abs(s) ** 2)) for n, s in signals.items()}     # unit power, as in main()
    rng = np.random.default_rng(so.SEED)
    rmse = {n: np.zeros(len(so.SNR_SWEEP_DB)) for n in signals}
    for i, snr in enumerate(so.SNR_SWEEP_DB):            # same loop order as main(): SNR outer, signal inner
        for n, s in signals.items():
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, rmse[n][i] = so.monte_carlo_roc_rmse(s, snr, trials, so.TRUE_DISTANCE_M, so.fs, n,
                                                           rng=rng, verbose=False)
        if not quiet:
            print(f"SNR {snr:6.2f} dB  " + "  ".join(f"{n}: {rmse[n][i]:8.3f} m" for n in signals), flush=True)
    so.append_rmse_to_csv(csv_path, so.SNR_SWEEP_DB, rmse)
    return rmse


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["wideband", "original"], required=True)
    ap.add_argument("--waveform", required=True)
    ap.add_argument("--trials", type=int, default=1_000_000)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    wf = os.path.abspath(args.waveform)
    tag = os.path.splitext(os.path.basename(wf))[0].replace("simulation_results_", "")
    csv_path = os.path.join(GENERATED, f"RMSE_{tag}_{args.mode}.csv")
    os.makedirs(GENERATED, exist_ok=True)
    so = load_sensing_module()
    if args.mode == "wideband":
        wideband(so, wf, args.trials, csv_path, args.quiet)
    else:
        so.FILENAME, so.FILE_TAG, so.RMSE_CSV_FILENAME, so.N_TRIALS_SWEEP = wf, tag, csv_path, args.trials
        cwd = os.getcwd(); os.chdir(GENERATED)
        try:
            so.main()
        finally:
            os.chdir(cwd)
    print(f"appended to {csv_path}")


if __name__ == "__main__":
    main()
