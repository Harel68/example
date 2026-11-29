"""
One entry point for reproducing and checking the paper's results (everything up to Solution C).

    python reproduce.py verify      # ~10 min: every check below, PASS/FAIL table
    python reproduce.py paper-a     # ~15 min: regenerate solution A exactly as for the paper (Table II row A)
    python reproduce.py figures     # ~5 min : Figs. 3, 4, 6, 7, 8, 9, 14 into results/generated/
    python reproduce.py list-long   # the long jobs (full SER / RMSE Monte Carlo, Pareto search)

Every number is computed with the original code (spec_null/, notebook cells verbatim) and compared
with the paper (Tables I, II) or with the paper's figure data (results/article_data/*.dat).
"""
import argparse
import os
import sqlite3
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from spec_null.run_cells import ARTICLE, GENERATED, HERE, REFERENCE, run_cell     # noqa: E402

PY = sys.executable
RESULTS = []

# ------------------------------------------------------------------ paper values
TABLE_I = {1259: {"lr": 0.026, "beta_nulls": 97.2, "beta_norm": 0.2, "beta_smooth": 0.1, "beta_div1": 0.1,
                  "beta_div2": 1.9, "beta_pslr": 0.1, "beta_islr": 0.5},
           871: {"lr": 0.081, "beta_nulls": 1.2, "beta_norm": 26.6, "beta_smooth": 5.1, "beta_div1": 0.1,
                 "beta_div2": 1.3, "beta_pslr": 0.3, "beta_islr": 65.4}}
TABLE_II = {"LFM": (-13.46, -9.83, -13.48, -9.54), "Vouras": (-20.47, -0.15, -12.16, 0.68),
            "Opt. A": (-38.63, -15.83, -1.50, 1.48), "Opt. B": (-40.32, -19.97, -2.83, 0.04)}


def record(name, ok, detail):
    RESULTS.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def dat(name):
    import numpy as np
    path = os.path.join(ARTICLE, name)
    with open(path) as fh:
        header = fh.readline().split()
    return header, np.loadtxt(path, skiprows=1)


def sensing_module():
    import importlib.util, io, contextlib
    spec = importlib.util.spec_from_file_location("so", os.path.join(HERE, "sensing_operation_claude.py"))
    so = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(so)
    return so


def db_trials():
    con = sqlite3.connect(f"file:{os.path.join(REFERENCE, 'optuna_study.db')}?mode=ro", uri=True)
    rows = con.execute("SELECT t.number, v.objective, v.value FROM trials t JOIN trial_values v "
                       "ON t.trial_id = v.trial_id WHERE t.state = 'COMPLETE'").fetchall()
    vals = {}
    for n, o, v in rows:
        vals.setdefault(n, {})[o] = v
    params = {}
    for n, k, v in con.execute("SELECT t.number, p.param_name, p.param_value FROM trials t JOIN trial_params p "
                               "ON t.trial_id = p.trial_id WHERE t.number IN (871, 1259)"):
        params.setdefault(n, {})[k] = v
    return vals, params


# ------------------------------------------------------------------ checks
def check_table1_and_fig6():
    import numpy as np
    vals, params = db_trials()
    worst = 0.0
    for n, ref in TABLE_I.items():
        p = params[n]; s = sum(v for k, v in p.items() if k != "lr")
        worst = max([worst, abs(round(p["lr"], 3) - ref["lr"])] +
                    [abs(round(100 * p[k] / s, 1) - ref[k]) for k in ref if k != "lr"])
    record("Table I (beta weights of #1259, #871) from optuna_study.db", worst < 1e-9, f"max |diff| {worst:.1g}")
    _, a = dat("pareto_all_trials.dat")
    err = max(abs(vals[int(r[0])][k] - r[1 + k]) for r in a for k in range(3))
    record("Fig. 6 data: 1 344 trials vs pareto_all_trials.dat", len(a) == 1344 and err < 1e-5, f"max |diff| {err:.1e} dB")
    _, f = dat("pareto_front.dat")
    P = np.array([[vals[n][0], vals[n][1], vals[n][2]] for n in sorted(vals)]); nums = np.array(sorted(vals))
    front = [n for n, p in zip(nums, P) if not np.any(np.all(P <= p, 1) & np.any(P < p, 1))]
    record("Fig. 6 data: Pareto front vs pareto_front.dat", sorted(front) == sorted(int(x) for x in f[:, 0]),
           f"{len(front)} non-dominated trials")


def check_optuna_rerun():
    out = subprocess.run([PY, os.path.join(ROOT, "experiments", "export_waveform.py"), "--trial", "1259",
                          "--recipe", "optuna"], capture_output=True, text=True).stdout
    line = [l for l in out.splitlines() if "max |difference|" in l]
    record("Optuna trial #1259 re-run vs optuna_study.db", bool(line) and "PASS" in line[0],
           line[0].strip() if line else out[-300:])


def check_fig7_8_table2():
    import numpy as np, torch
    T, B, N, NF = 60e-6, 2e6, 600, 2 ** 14
    t = np.linspace(0, T, N, endpoint=False)
    A = np.load(os.path.join(REFERENCE, "simulation_results_1259.npz")); Bd = np.load(os.path.join(REFERENCE, "simulation_results_871.npz"))
    sig = {"LFM": np.exp(1j * np.pi * (B / T) * t ** 2), "Vouras": Bd["s_lin"], "Opt. A": A["s_nulled"], "Opt. B": Bd["s_nulled"]}
    psd = lambda s: (lambda S: S - S.max())(20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(s, NF))) + 1e-15))
    mf = lambda s: (lambda r: np.maximum(20 * np.log10(r / r.max() + 1e-300), -120))(np.abs(np.correlate(s, s, "full")))
    _, p = dat("psd_all (2).dat"); _, m = dat("matched_filter_all (2).dat")
    e1 = max(np.abs(psd(sig[k]) - p[:, j]).max() for k, j in (("LFM", 1), ("Opt. B", 2), ("Opt. A", 3), ("Vouras", 4)))
    e2 = max(np.abs(mf(sig[k]) - m[:, j]).max() for k, j in (("LFM", 1), ("Opt. B", 2), ("Opt. A", 3), ("Vouras", 4)))
    record("Fig. 7 PSD (LFM, A, B, linearized) vs psd_all (2).dat", e1 < 1e-5, f"max |diff| {e1:.1e} dB")
    record("Fig. 8 matched filter vs matched_filter_all (2).dat", e2 < 1e-5, f"max |diff| {e2:.1e} dB")
    # Table II: no-filter columns with the optimiser's metric (notebook cell 3), LPF columns with the sensing module
    g = {}
    run_cell("opt_cell00_setup.py", g); run_cell("opt_cell03_pslr_islr_torch.py", g)
    so = sensing_module(); worst = 0.0; rows = []
    for k, s in sig.items():
        _, pslr, islr = g["calculate_mf_pslr_islr_torch"](torch.tensor(s), db=True)
        sf = so.bandpass_filter(s, so.fs, 0, so.B)
        _, pf, if_ = so.calculate_mf_pslr_islr_numpy(sf, so.B, so.fs, db=True)
        got = (pslr.item(), islr.item(), pf, if_)
        worst = max(worst, max(abs(round(x, 2) - y) for x, y in zip(got, TABLE_II[k])))
        rows.append(f"{k} " + "/".join(f"{x:.2f}" for x in got))
    record("Table II rows LFM / Vouras / A / B (4 columns)", worst <= 0.0101, f"max |diff| {worst:.2f} dB  [{'; '.join(rows)}]")


def check_fig14():
    import numpy as np
    so = sensing_module()
    _, a = dat("ambiguity_all.dat")
    d = np.load(os.path.join(REFERENCE, "simulation_results_871.npz"))
    sig = {2: np.exp(1j * np.pi * (so.B / so.T) * so.t ** 2), 3: d["s_lin"], 4: d["s_nulled"]}
    worst = 0.0
    for col, s in sig.items():
        dl, dp, m = so.calculate_ambiguity_function(so.bandpass_filter(s, so.fs, 0, so.B), so.fs, max_doppler=50e3)
        m = np.maximum(20 * np.log10(m / m.max() + 1e-12), -40)
        di = {round(v * 1e6, 3): j for j, v in enumerate(dl)}; fi = {round(v, 1): i for i, v in enumerate(dp)}
        got = np.array([m[fi[round(r[1], 1)], di[round(r[0], 3)]] for r in a])
        worst = max(worst, np.abs(got - a[:, col]).max())
    record("Fig. 14 (a)-(c) ambiguity (LPF chirp, linearized, B) vs ambiguity_all.dat", worst < 1e-3, f"max |diff| {worst:.1e} dB")


def check_single_null():
    import numpy as np
    subprocess.run([PY, os.path.join(ROOT, "experiments", "single_null.py")], capture_output=True, text=True)
    d = np.load(os.path.join(GENERATED, "simulation_results_one_null.npz"))
    NF = 2 ** 14
    psd = lambda s: (lambda S: S - S.max())(20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(s, NF))) + 1e-15))
    mf = lambda s: (lambda r: np.maximum(20 * np.log10(r / r.max() + 1e-300), -120))(np.abs(np.correlate(s, s, "full")))
    _, p = dat("psd_all (1).dat"); _, m = dat("matched_filter_all (1).dat")
    e1, e2 = np.abs(psd(d["s_nulled"]) - p[:, 2]).max(), np.abs(mf(d["s_nulled"]) - m[:, 2]).max()
    e3 = max(np.abs(psd(d["s_lin"]) - p[:, 3]).max(), np.abs(mf(d["s_lin"]) - m[:, 3]).max())
    record("Fig. 3-4 single null (re-optimised) vs psd/matched_filter_all (1).dat", e1 < 0.1 and e2 < 0.1 and e3 < 1e-5,
           f"PSD {e1:.3f} dB, MF {e2:.4f} dB (proposed); linearized {e3:.0e} dB")


def check_ser_quick():
    import numpy as np, csv
    tmp = os.path.join(GENERATED, "SER_verify.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    subprocess.run([PY, os.path.join(ROOT, "experiments", "ser_monte_carlo.py"), "--waveform",
                    os.path.join(REFERENCE, "simulation_results_871.npz"), "--snr-max", "10", "--csv", tmp],
                   capture_output=True, text=True)
    rows = list(csv.reader(open(tmp)))
    isac = [float(x) for x in rows[1][1:]]; vou = [float(x) for x in rows[2][1:]]
    _, a = dat("SER_all_wideband.dat")
    e = max(max(abs(x - y) for x, y in zip(isac, a[:6, 4])), max(abs(x - y) for x, y in zip(vou, a[:6, 2])))
    record("Fig. 9 SER, B and linearized, 0-10 dB (seeded) vs SER_all_wideband.dat", e < 1e-8,
           f"max |diff| {e:.1e} (bit-exact; 12-14 dB: run the full experiment)")


def check_rmse_spot():
    import numpy as np
    so = sensing_module(); _, a = dat("RMSE_all_wideband_new.dat")
    d871 = np.load(os.path.join(REFERENCE, "simulation_results_871.npz")); d1259 = np.load(os.path.join(REFERENCE, "simulation_results_1259.npz"))
    sig = {1: np.exp(1j * np.pi * (so.B / so.T) * so.t ** 2), 2: d871["s_nulled"], 3: d1259["s_nulled"], 4: d871["s_lin"]}
    worst = 0.0
    for idx in (70, 85, 99):                       # -8.2, -6.1, -4.1 dB
        for col, s in sig.items():
            _, _, r = so.monte_carlo_roc_rmse(s, a[idx, 0], 100000, so.TRUE_DISTANCE_M, so.fs, "x",
                                              rng=np.random.default_rng(idx), verbose=False)
            worst = max(worst, abs(r / a[idx, col] - 1))
    record("Fig. 10 RMSE (no receiver filter), 3 high-SNR points, 1e5 trials vs RMSE_all_wideband_new.dat",
           worst < 0.03, f"max relative diff {100 * worst:.1f} % (statistical; full curve: list-long)")


def verify():
    t0 = time.time()
    print("Checking against the paper and results/article_data/ ...\n")
    for f in (check_table1_and_fig6, check_fig7_8_table2, check_fig14, check_optuna_rerun,
              check_single_null, check_ser_quick, check_rmse_spot):
        try:
            f()
        except Exception as e:                      # keep going, report the failure
            record(f.__name__, False, f"error: {e}")
    n_ok = sum(ok for _, ok, _ in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} checks passed in {(time.time() - t0) / 60:.1f} min")
    return n_ok == len(RESULTS)


def paper_a():
    out = os.path.join(GENERATED, "simulation_results_1259_paper.npz")
    subprocess.run([PY, os.path.join(ROOT, "experiments", "export_waveform.py"), "--trial", "1259", "--recipe", "paper"], check=True)
    import numpy as np, torch
    g = {}; run_cell("opt_cell00_setup.py", g); run_cell("opt_cell03_pslr_islr_torch.py", g)
    so = sensing_module(); s = np.load(out)["s_nulled"]
    _, p, i = g["calculate_mf_pslr_islr_torch"](torch.tensor(s), db=True)
    _, pf, if_ = so.calculate_mf_pslr_islr_numpy(so.bandpass_filter(s, so.fs, 0, so.B), so.B, so.fs, db=True)
    got = (p.item(), i.item(), pf, if_)
    ok = max(abs(round(x, 2) - y) for x, y in zip(got, TABLE_II["Opt. A"])) <= 0.0101
    print(f"Solution A regenerated: PSLR {got[0]:.2f}  ISLR {got[1]:.2f}  with LPF {got[2]:.2f} / {got[3]:.2f}  "
          f"(paper {TABLE_II['Opt. A']}) -> {'PASS' if ok else 'FAIL'}")


def figures():
    for s in ("make_fig6.py", "make_fig7_8.py", "make_fig9.py", "make_fig14.py"):
        subprocess.run([PY, os.path.join(ROOT, "figures", s)], check=True)
    if not os.path.exists(os.path.join(GENERATED, "simulation_results_one_null.npz")):
        subprocess.run([PY, os.path.join(ROOT, "experiments", "single_null.py")], check=True)
    subprocess.run([PY, os.path.join(ROOT, "figures", "make_fig3_4.py")], check=True)


LONG = """Long jobs (one CPU core):
  SER, full 0-14 dB (Fig. 9)          python experiments/ser_monte_carlo.py --waveform results/reference/simulation_results_1259.npz   (~45 min)
                                      python experiments/ser_monte_carlo.py --waveform results/reference/simulation_results_871.npz    (~45 min)
                                      python figures/make_fig9.py --csv results/generated/SER_results_r1.csv
  RMSE, 1e6 trials (Fig. 10)          python experiments/sensing.py --mode wideband --waveform results/reference/simulation_results_1259.npz   (~4.4 h)
                                      python experiments/sensing.py --mode wideband --waveform results/reference/simulation_results_871.npz    (~4.4 h)
                                      python figures/make_fig10.py
  Original sensing script (LPF)       python experiments/sensing.py --mode original --waveform results/reference/simulation_results_871.npz   (~4.4 h)
  Pareto search, 1 344 trials         python experiments/pareto_search.py                                                            (~26 h)"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["verify", "paper-a", "figures", "list-long"])
    cmd = ap.parse_args().command
    os.makedirs(GENERATED, exist_ok=True)
    if cmd == "verify":
        sys.exit(0 if verify() else 1)
    elif cmd == "paper-a":
        paper_a()
    elif cmd == "figures":
        figures()
    else:
        print(LONG)


if __name__ == "__main__":
    main()
