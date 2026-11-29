"""
Single-null experiment (paper Section IV-B, Fig. 3-4).

    python experiments/single_null.py          # ~3 min -> results/generated/simulation_results_one_null.npz

Runs the original cells with the settings stated in the paper and stored in the notebook:
  cell 0  with the null list set to the 2^14-FFT bin nearest 0.4 MHz (as in its commented block)
  cell 1  linearized (Vouras) initial phase - a well-conditioned 2x2 system
  cell 3  PSLR / ISLR
  cell 4  (non_linear_eq3_producing_C.ipynb) with lr = 0.01, all beta = 1, 50 000 iterations and the
          "# one null:" normalisation block of that cell (null-width terms off: norm_div = 0)
  cells 5, 6  null depths + save
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spec_null.optimizer_setup import SINGLE_NULL_EDIT, setup                 # noqa: E402
from spec_null.run_cells import GENERATED, run_cell, set_line                # noqa: E402

ONE_NULL_ANCHORS = {           # the "# one null:" block of the cell (commented there)
    "norm_norm": "1/12.377391138907695", "norm_div1": "0", "norm_div2": "0",
    "norm_nulls": "1/0.46179487055553126", "norm_pslr": "1/0.04657709046394562",
    "norm_islr": "1/0.11674486206525744", "norm_smooth": "1/3.3783233686063587",
}


def main():
    g = setup(start="linearized", nulls_edit=SINGLE_NULL_EDIT)
    edits = [set_line("lr", "0.01")]
    edits += [set_line(k, "1") for k in ["beta_smooth", "beta_norm", "beta_pslr", "beta_islr",
                                         "beta_div1", "beta_div2", "beta_nulls"]]
    edits += [set_line(k, v) for k, v in ONE_NULL_ANCHORS.items()]
    run_cell("optC_cell04_single_run.py", g, edits=edits)
    out = os.path.join(GENERATED, "simulation_results_one_null.npz")
    run_cell("opt_cell05_show_null.py", g, cwd=GENERATED)
    run_cell("opt_cell06_save_npz.py", g, edits=[set_line("filename", repr(out))], cwd=GENERATED)
    print(f"null at {g['null_freqs'][0] / 1e6:.6f} MHz, best epoch {g['best_epoch']}; wrote {out}")


if __name__ == "__main__":
    main()
