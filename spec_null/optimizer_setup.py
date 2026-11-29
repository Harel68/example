"""
Prepares the optimisation notebook's namespace by running its first cells (verbatim):

    cell 0  system set-up (T, B, Fs, N, chirp, null frequencies, steering matrix, z)
    cell 1  linearized (Vouras) phase  -> phi_start, s_lin
    cell 2  zero phase                 -> phi_start = 0      (only for start="zero")
    cell 3  calculate_mf_pslr_islr_torch  (PSLR / ISLR used inside the loss)

Cell 2 also sets s_lin to the plain chirp; the linearized s_lin from cell 1 is restored
afterwards, because s_lin is the "Vouras" waveform that is saved and plotted.
For the 52-null case s_lin is taken from the reference file used in the paper, because the
linearized solution is ill-conditioned (Gram matrix condition number ~3e13) and differs
slightly between machines; the single null is well conditioned and computed on the fly.
"""
import os

from .run_cells import REFERENCE, run_cell


def setup(start="zero", nulls_edit=None, s_lin_from_reference=True):
    import numpy as np
    import torch
    g = {}
    run_cell("opt_cell00_setup.py", g, edits=[nulls_edit] if nulls_edit else ())
    run_cell("opt_cell01_linearized_start.py", g)
    s_lin_linearized = g["s_lin"]
    if start == "zero":
        run_cell("opt_cell02_zero_start.py", g)
        g["s_lin"] = s_lin_linearized
    elif start != "linearized":
        raise ValueError("start must be 'zero' or 'linearized'")
    run_cell("opt_cell03_pslr_islr_torch.py", g)
    if s_lin_from_reference and nulls_edit is None:
        ref = np.load(os.path.join(REFERENCE, "simulation_results_871.npz"))["s_lin"]
        g["s_lin"] = torch.tensor(ref)
    return g


SINGLE_NULL_EDIT = ("nulls = OFDM_freqs(64, T=T, only_active=True)",
                    "nulls = [int(np.round(0.4e6 / (Fs / N_fft))) * (Fs / N_fft)]")
