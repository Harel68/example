"""
Stage 2 - turn one trial of the Optuna study into a waveform file.

    python experiments/export_waveform.py --trial 1259 --recipe optuna    # ~1.5 min
    python experiments/export_waveform.py --trial 1259 --recipe paper     # ~15 min, the paper's solution A

recipe "optuna": runs the notebook's Optuna objective (cell 14) with the trial's stored parameters,
                 i.e. exactly the computation recorded in optuna_study.db, and checks the three
                 objectives against the database.  One line is added before the objective's
                 `return` to keep a copy of best_phi (the objective itself only returns numbers).
recipe "paper" : runs the single-run cell used to export the paper's waveforms
                 (non_linear_eq3_producing_C.ipynb, cell 4) with the trial's parameters typed in
                 rounded to 4 decimals, as was done by hand.  Zero start, 50 000 iterations.
                 For trial 1259 this reproduces Table II, row "Opt. A", exactly.
Both then run notebook cells 5 (spectrum, null depths) and 6 (save the .npz).

Output: results/generated/simulation_results_<trial>_<recipe>.npz
"""
import argparse
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spec_null.optimizer_setup import setup                                  # noqa: E402
from spec_null.run_cells import GENERATED, REFERENCE, run_cell, set_line     # noqa: E402

PARAMS = ["lr", "beta_smooth", "beta_norm", "beta_pslr", "beta_islr", "beta_div1", "beta_div2", "beta_nulls"]


def load_trial(number, db=os.path.join(REFERENCE, "optuna_study.db")):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tid = con.execute("SELECT trial_id FROM trials WHERE number = ? AND state = 'COMPLETE'", (number,)).fetchone()
    if tid is None:
        sys.exit(f"trial {number} not found in {db}")
    params = dict(con.execute("SELECT param_name, param_value FROM trial_params WHERE trial_id = ?", tid).fetchall())
    values = [v for _, v in sorted(con.execute("SELECT objective, value FROM trial_values WHERE trial_id = ?", tid).fetchall())]
    return params, values


def run_optuna_recipe(g, params):
    import optuna
    capture = "    _CAPTURE['best_phi'] = best_phi.detach().clone()\n    # Return the true dB values for Optuna to minimize\n"
    g["_CAPTURE"] = {}
    run_cell("opt_cell14_optuna_objective.py", g, stop_before="# Run the study",
             edits=[("    # Return the true dB values for Optuna to minimize\n", capture)])
    values = g["objective"](optuna.trial.FixedTrial(params))
    g["best_phi"] = g["_CAPTURE"]["best_phi"]
    return list(values)


def run_paper_recipe(g, params):
    edits = [set_line(k, repr(round(params[k], 4))) for k in PARAMS]
    run_cell("optC_cell04_single_run.py", g, edits=edits)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--recipe", choices=["optuna", "paper"], default="optuna")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    params, db_values = load_trial(args.trial)
    print(f"trial {args.trial}, recipe '{args.recipe}'")
    g = setup(start="zero")
    values = run_optuna_recipe(g, params) if args.recipe == "optuna" else run_paper_recipe(g, params)

    out = args.out or os.path.join(GENERATED, f"simulation_results_{args.trial}_{args.recipe}.npz")
    run_cell("opt_cell05_show_null.py", g, cwd=GENERATED)
    run_cell("opt_cell06_save_npz.py", g, edits=[set_line("filename", repr(os.path.abspath(out)))], cwd=GENERATED)

    if values is not None:
        err = max(abs(a - b) for a, b in zip(values, db_values))
        print(f"  objectives  database: {['%.8f' % v for v in db_values]}")
        print(f"              this run: {['%.8f' % v for v in values]}")
        print(f"  max |difference| = {err:.2e} dB -> {'PASS' if err < 1e-5 else 'FAIL'}")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
