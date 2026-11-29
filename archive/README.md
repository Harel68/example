# Archive

Original material kept unchanged for reference. Nothing in the reproduction pipeline reads from here.

| Path | What it is |
|---|---|
| `notebooks/non_linear_eq3.ipynb` | Development notebook of the optimizer and the Optuna study (source of `spec_null/notebook_cells/opt_*`) |
| `notebooks/non_linear_eq3_producing_C.ipynb` | Copy of the optimizer notebook whose cell 4 was used for the paper's waveform exports (source of `optC_cell04_single_run.py`) |
| `notebooks/ofdm_creation.ipynb` | SER notebook (source of `spec_null/notebook_cells/ser_*`) |
| `scripts/non_linear_perf.py`, `scripts/optimal_phasor*.npy` | Early 3-null (0.2 / 0.3 / 0.4 MHz) experiment, not in the paper |
| `scripts/sensing_operation.py` | Earlier version of `sensing_operation_claude.py` |
| `scripts/PSLR_ISLR_ISAC.py` | PSLR/ISLR of the composite ISAC signal; expects keys absent from the stored files |
| `scripts/SER_and_RMSE_figures.py` | Earlier figure script (hard-coded SER values, reads a missing `RMSE_all.xlsb`) → replaced by `figures/make_fig9.py`, `make_fig10.py` |
| `scripts/simulation_results.npz` | Early waveform file, not used in the paper |
| `scripts/SER_results_r5.csv` | SER for r = 5 (not in the paper) |
| `scripts/README_old.md` | The repository's previous README |
