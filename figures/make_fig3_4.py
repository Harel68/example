"""
Fig. 3 (PSD), Fig. 4 (matched filter) and the phase plot of the single-null experiment.

    python experiments/single_null.py          # first: writes results/generated/simulation_results_one_null.npz
    python figures/make_fig3_4.py

Runs figures/figures_making_one_null.py (the original script, unchanged) inside results/generated/.
Writes fig_psd_one_null.png, fig_mf_one_null_closeup.png, fig_phase_one_null.png.
"""
import os
import runpy

from _common import GENERATED

HERE = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(GENERATED, "simulation_results_one_null.npz")):
    raise SystemExit("run experiments/single_null.py first")
cwd = os.getcwd(); os.chdir(GENERATED)
try:
    runpy.run_path(os.path.join(HERE, "figures_making_one_null.py"), run_name="__main__")
finally:
    os.chdir(cwd)
print("wrote fig_psd_one_null.png, fig_mf_one_null_closeup.png, fig_phase_one_null.png in results/generated/")
