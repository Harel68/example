"""
Stage 1 - the multi-objective search (paper Section IV-D). Long: ~70 s per trial, ~26 h for 1 344 trials.

    python experiments/pareto_search.py --trials 1344                     # the paper's study size
    python experiments/pareto_search.py --trials 4 --population 2         # smoke test (~5 min)

Runs the notebook's Optuna cell (cell 14) verbatim, with the study size set as in the paper
(NSGA-II population 50, 1 344 trials) and a storage file so results are kept:
results/generated/optuna_study.db.  Each trial starts from a zero phase and runs 5 000 Adam iterations.

NSGA-II's sampling is not seeded, so a new study visits different beta vectors than the committed
results/reference/optuna_study.db. Any single trial of the committed study is reproduced exactly by
experiments/export_waveform.py --recipe optuna.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spec_null.optimizer_setup import setup                                  # noqa: E402
from spec_null.run_cells import GENERATED, run_cell                          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=1344)
    ap.add_argument("--population", type=int, default=50)
    ap.add_argument("--storage", default=os.path.join(GENERATED, "optuna_study.db"))
    args = ap.parse_args()
    os.makedirs(GENERATED, exist_ok=True)
    g = setup(start="zero")
    run_cell("opt_cell14_optuna_objective.py", g, quiet=False, edits=[
        ('    directions=["minimize", "minimize", "minimize"],',
         f'    directions=["minimize", "minimize", "minimize"], storage={"sqlite:///" + os.path.abspath(args.storage)!r},'
         ' study_name="spectral_nulling", load_if_exists=True,'),
        ("NSGAIISampler(population_size=2)", f"NSGAIISampler(population_size={args.population})"),
        ("study.optimize(objective, n_trials=2)", f"study.optimize(objective, n_trials={args.trials})"),
    ])
    print(f"study stored in {args.storage}")


if __name__ == "__main__":
    main()
