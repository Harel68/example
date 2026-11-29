"""
Fig. 6 - Pareto front with the linearized solution and trials #871 / #1259.

    python figures/make_fig6.py

Runs the notebook's own figure cells verbatim: cell 17 (min-max normalisation over all trials
plus the linearized point) and cell 26 (combined 3-D + 2-D figure), on results/reference/optuna_study.db.
Writes pareto_combined_ieee.png/.pdf (the paper figure) and the separate 3-D / 2-D plots.
"""
import os

from _common import GENERATED, REFERENCE
from spec_null.optimizer_setup import setup
from spec_null.run_cells import run_cell

g = setup(start="zero")
db = "sqlite:///" + os.path.join(REFERENCE, "optuna_study.db").replace("\\", "/")
run_cell("opt_cell17_pareto_normalize.py", g, cwd=GENERATED,
         edits=[("db_file_path = 'sqlite:///optuna_study.db'", f"db_file_path = {db!r}")])
run_cell("opt_cell26_pareto_figure.py", g, cwd=GENERATED)
print(f"Pareto front: {len(g['pareto_data']['x'])} trials; linearized (normalised) = {g['vouras_norm'].round(3)}")
print("wrote pareto_combined_ieee.png/.pdf in results/generated/")
