# Notebook cells (verbatim)

Each file is the exact source of one notebook cell. They are not imported as modules; `spec_null/run_cells.py` executes them in order in one shared namespace, like "Run All".
The only edits a runner makes are the lines a person would type by hand (β values, iterations, file name). Each edit must match exactly once, or the run stops.

| File | Notebook | Cell | Content |
|---|---|---|---|
| `opt_cell00_setup.py` | `non_linear_eq3.ipynb` | 0 | T, B, Fs, N, chirp, 52 OFDM null frequencies, steering matrix, `z` |
| `opt_cell01_linearized_start.py` | `non_linear_eq3.ipynb` | 1 | Linearized (Vouras) phase `phi_start`, `s_lin` |
| `opt_cell02_zero_start.py` | `non_linear_eq3.ipynb` | 2 | Zero phase `phi_start` (also sets `s_lin` to the chirp — restored by `optimizer_setup.py`) |
| `opt_cell03_pslr_islr_torch.py` | `non_linear_eq3.ipynb` | 3 | `calculate_mf_pslr_islr_torch` — differentiable PSLR / ISLR |
| `opt_cell05_show_null.py` | `non_linear_eq3.ipynb` | 5 | Spectrum of `best_phi`, exact null depths |
| `opt_cell06_save_npz.py` | `non_linear_eq3.ipynb` | 6 | Saves `simulation_results*.npz` |
| `opt_cell14_optuna_objective.py` | `non_linear_eq3.ipynb` | 14 | Optuna objective (zero start, 5 000 Adam iterations) and NSGA-II study |
| `opt_cell17_pareto_normalize.py` | `non_linear_eq3.ipynb` | 17 | Min–max normalisation of all trials + linearized point; separate Pareto plots |
| `opt_cell26_pareto_figure.py` | `non_linear_eq3.ipynb` | 26 | Paper Fig. 6 (combined 3-D + 2-D, trials #871 / #1259) |
| `optC_cell04_single_run.py` | `non_linear_eq3_producing_C.ipynb` | 4 | Single optimisation run used to export the paper's waveforms (50 000 iterations) |
| `ser_cell00_imports.py` … `ser_cell06_ser_comp.py` | `ofdm_creation.ipynb` | 0–6 | Imports, style, waveform loading, OFDM transmitter, AWGN channel, receiver, `SER_Comp` |
| `ser_cell08_ser_loop.py` | `ofdm_creation.ipynb` | 8 | SER loop over SNR (seeded with `np.random.seed(42)`) |
