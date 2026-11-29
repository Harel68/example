# Article figure data

The data files behind the figures in the paper (as exported for TikZ/pgfplots), unchanged.
`python reproduce.py verify` recomputes them from the code and compares.

| File | Paper figure | Columns | Reproduced by |
|---|---|---|---|
| `psd_all (1).dat`, `matched_filter_all (1).dat` | Fig. 3, 4 — single null | chirp, proposed, linearized | `experiments/single_null.py` (proposed within 0.04 dB; others exact) |
| `pareto_all_trials.dat`, `pareto_front.dat`, `pareto_front_unique.dat`, `pareto_front_norm.dat`, `pareto_dominated.dat`, `pareto_selected_871_1259.dat` | Fig. 6 | raw / normalised objectives per trial | `results/reference/optuna_study.db` (exact) |
| `psd_all (2).dat`, `psd_all_tikz (1).dat` | Fig. 7 | chirp, B (#871), A (#1259), linearized | reference waveforms (exact) |
| `matched_filter_all (2).dat` | Fig. 8 | chirp, B, A, linearized | reference waveforms (exact) |
| `SER_all_wideband.dat` | Fig. 9 | theory, linearized, A, B | `experiments/ser_monte_carlo.py` (B and linearized bit-exact) |
| `RMSE_all_wideband_new.dat` | Fig. 10 | chirp, B, A, linearized — **no receiver filter** | `experiments/sensing.py --mode wideband` (statistical) |
| `ambiguity_all.dat`, `ambiguity_all_tikz.dat` | Fig. 14 | LFM, linearized, B (after LPF), C | `figures/make_fig14.py` (columns LFM, linearized, B exact) |
| `SER_lpf_considered.dat` | Fig. 11 | Solution C | — (Solution C not yet in the repository) |
| `RMSE_871_lpf_considered.dat` | Fig. 13 | Solution C, after LPF | — |
| `psd_all.dat`, `psd_all_tikz.dat`, `psd_all_tikz_2048.dat`, `matched_filter_all.dat` | Solution C (Fig. 12) / earlier versions | chirp, a waveform that is not in the repository, linearized | — |
