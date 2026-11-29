"""
Radar waveform comparison: Ideal LFM chirp vs. spectrally-shaped ISAC signal
vs. spectrally-shaped "Vouras" signal.

Pipeline:
  1. Load / build the three waveforms.
  1.5 Print time/frequency-domain diagnostics BEFORE filtering (Wideband).
  2. Bandpass-filter them to [0, B].
  3. Print time/frequency-domain diagnostics AFTER filtering.
  4. Plot power spectra after filtering.
  5. Monte-Carlo ROC curve at a single "hard" operating-point SNR.
  6. Single-draw correlation (matched-filter) comparison at a friendlier,
     illustrative SNR.
  7. Range-estimation RMSE vs. SNR sweep (with CRLB bounds & markers). Each
     run's (Signal, SNR_dB, RMSE_m) rows are appended to RMSE_871.csv
     (existing content is never overwritten).
  8. Ambiguity functions (delay/Doppler), normalized and plotted in dB so the
     mainlobe/sidelobe structure is actually visible.

All figures follow the IEEEtran style set by configure_ieee_style() (no
per-figure figsize/fontsize overrides), and are saved as PNGs with names
ending in the digits from FILENAME (e.g. "..._871.png").
"""

import os
import re
import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftfreq
from sklearn.metrics import roc_curve

import helper_functions as hlp

def configure_ieee_style():
    """Configures matplotlib for IEEE publication standards."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'figure.dpi': 600,      # Required for Line Art by IEEE
        'savefig.dpi': 600,     
        'lines.linewidth': 1.5,
        'lines.markersize': 4,
        'figure.figsize': (3.5, 2.6)
    })

configure_ieee_style()

# ============================================================
# Parameters
# ============================================================
c = 3e8                    # speed of light [m/s]
B = 2e6                    # signal bandwidth [Hz]
fs = 5 * B                 # sample rate [Hz]
T = 60e-6                  # pulse duration [s]
t = np.arange(0, T, 1 / fs)

TRUE_DISTANCE_M = 1500.15     # target range used for ROC / correlation plots
MAX_DISTANCE_M = 3000      # unambiguous search window (used everywhere, once)

SNR_DB_ROC = -26           # challenging operating point for the single ROC curve
SNR_DB_ILLUSTRATIVE = 8    # friendlier SNR just for the "what does the
                           # correlation peak look like" plot -- at -26 dB a
                           # *single* noise draw is dominated by noise and the
                           # plot looks like meaningless static, regardless of
                           # which waveform is used.
N_TRIALS_ROC = 100
N_TRIALS_SWEEP = 1_000_000
SNR_SWEEP_DB = np.arange(-18, -4, 0.14)

FILENAME = 'simulation_results_1259.npz'
SEED = 42                  # reproducible Monte-Carlo runs
MC_CHUNK = 5000            # trials processed per vectorized batch

# Digits from FILENAME (e.g. "871"), used to tag every saved figure so it's
# traceable back to the input file it was generated from.
_tag_match = re.search(r'(\d+)', FILENAME)
FILE_TAG = _tag_match.group(1) if _tag_match else 'output'

RMSE_CSV_FILENAME = 'RMSE_1259_new.csv'  # results are appended here, never overwritten

rng = np.random.default_rng(SEED)


def calculate_mf_pslr_islr_numpy(signal, B, Fs, db=False):
    # Calculate the matched filter (auto-correlation)
    matched_filter = np.conj(signal[::-1])
    conv_len = len(signal) + len(matched_filter) - 1
    
    # Perform linear convolution via the frequency domain
    mf = np.fft.ifft(np.fft.fft(signal, n=conv_len) * np.fft.fft(matched_filter, n=conv_len))
    
    mf_abs = np.abs(mf)
    mf_db = 20 * np.log10(mf_abs + 1e-80)
    
    # Find the peak location dynamically and safely
    center_idx = np.argmax(mf_abs)
    
    # Dynamic search for nulls (first local minimum) left and right of the peak
    left_idx = center_idx
    while left_idx > 0 and mf_abs[left_idx - 1] <= mf_abs[left_idx]:
        left_idx -= 1
        
    right_idx = center_idx
    while right_idx < len(mf_abs) - 1 and mf_abs[right_idx + 1] <= mf_abs[right_idx]:
        right_idx += 1
        
    # Calculate minimum theoretical width in case of signals without clear nulls
    main_lobe_width_seconds = 2 / B
    margin_samples = int((main_lobe_width_seconds / 2) * Fs)
    
    # Take the maximum between the dynamic width found and the basic theoretical width
    start_idx = min(left_idx, max(0, center_idx - margin_samples))
    end_idx = max(right_idx + 1, min(len(mf_abs), center_idx + margin_samples + 1))
    
    # Split into regions (linear values only, DB calculated later if needed)
    main_lobe_linear = mf_abs[start_idx:end_idx]
    left_side_linear = mf_abs[:start_idx]
    right_side_linear = mf_abs[end_idx:]
    sidelobes_linear = np.concatenate((left_side_linear, right_side_linear))
    
    # Calculate energies using sum of squares (standard for discrete signals)
    main_lobe_energy = np.sum(main_lobe_linear ** 2)
    sidelobe_energy = np.sum(sidelobes_linear ** 2)
    
    # Find maximum values safely
    max_mainlobe_linear = np.max(main_lobe_linear)
    max_sidelobe_linear = np.max(sidelobes_linear) if len(sidelobes_linear) > 0 else 0.0
    
    if db:
        # Work directly with logarithmic values
        max_left_db = np.max(mf_db[:start_idx]) if len(left_side_linear) > 0 else -np.inf
        max_right_db = np.max(mf_db[end_idx:]) if len(right_side_linear) > 0 else -np.inf
        max_sidelobe_db = max(max_left_db, max_right_db)
        
        max_mainlobe_db = np.max(mf_db[start_idx:end_idx])
        
        pslr = max_sidelobe_db - max_mainlobe_db
        islr = 10 * np.log10(sidelobe_energy / (main_lobe_energy + 1e-80))
    else:
        # Linear power ratio calculation
        pslr = (max_sidelobe_linear / (max_mainlobe_linear + 1e-80)) ** 2
        islr = sidelobe_energy / (main_lobe_energy + 1e-80)
        
    return mf_db, pslr, islr

# ============================================================
# Helper: CRLB Bandwidth Calculation
# ============================================================
def compute_beta_rms(x, fs, nfft=2**14):
    """Calculate the RMS bandwidth (Gabor bandwidth) for CRLB."""
    X = np.fft.fftshift(fft(x, nfft))
    f = np.fft.fftshift(fftfreq(nfft, 1 / fs))
    P = np.abs(X) ** 2
    if np.sum(P) == 0:
        return 0
    P_norm = P / np.sum(P)
    f_center = np.sum(f * P_norm)
    beta_rms = np.sqrt(np.sum((f - f_center) ** 2 * P_norm))
    return beta_rms

# ============================================================
# CSV export (append-only)
# ============================================================
def append_rmse_to_csv(csv_path, snr_values, rmse_results):
    """
    Append RMSE-vs-SNR results to csv_path (mode='a' -- existing content is
    never replaced). A header row ('Signal', 'SNR_dB', 'RMSE_m') is written
    only the first time the file is created; later runs just add more rows,
    so results from multiple runs accumulate in one file.
    """
    file_has_content = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_has_content:
            writer.writerow(['Signal', 'SNR_dB', 'RMSE_m'])
        for name, rmse_arr in rmse_results.items():
            for snr_val, rmse_val in zip(snr_values, rmse_arr):
                writer.writerow([name, snr_val, rmse_val])
    print(f"  Appended {len(snr_values) * len(rmse_results)} rows to '{csv_path}'.")


# ============================================================
# Filtering
# ============================================================
def bandpass_filter(x, fs, f_low, f_high):
    """Brick-wall bandpass filter via FFT masking. Output is complex."""
    N = len(x)
    X = fft(x)
    freqs = fftfreq(N, 1 / fs)
    mask = (freqs >= f_low) & (freqs <= f_high)
    return ifft(X * mask)

def measure_occupied_band(x, fs, lo_frac=0.005, hi_frac=0.995, nfft=2**14):
    """
    99%-energy occupied band of x: (center_freq, bandwidth, f_lo, f_hi).
    Used purely as a sanity check that a signal actually lives where we
    assume it does before we bandpass-filter and correlate it.
    """
    Nfft = max(nfft, int(2 ** np.ceil(np.log2(len(x)))))
    X = np.fft.fftshift(fft(x, Nfft))
    f = np.fft.fftshift(fftfreq(Nfft, 1 / fs))
    P = np.abs(X) ** 2
    P = P / np.sum(P)
    cum = np.cumsum(P)
    f_lo = f[np.searchsorted(cum, lo_frac)]
    f_hi = f[np.searchsorted(cum, hi_frac)]
    return 0.5 * (f_lo + f_hi), (f_hi - f_lo), f_lo, f_hi


# ============================================================
# Diagnostic function
# ============================================================
def analyze_signal(name, x, fs):
    N = len(x)

    # --- Calculate weighted and occupied bandwidth ---
    beta_rms = compute_beta_rms(x, fs)

    Nfft = 2 ** 14
    X = np.fft.fftshift(fft(x, Nfft))
    f = np.fft.fftshift(fftfreq(Nfft, 1 / fs))
    P = np.abs(X) ** 2
    P_norm = P / np.sum(P)
    P_cumsum = np.cumsum(P) / np.sum(P)
    
    f_99_low = f[np.searchsorted(P_cumsum, 0.005)]
    f_99_high = f[np.searchsorted(P_cumsum, 0.995)]
    occupied_bw = f_99_high - f_99_low

    # --- Calculate PSLR and ISLR using the custom function ---
    # Note that we are using the global B (2e6)
    _, pslr_db, islr_db = calculate_mf_pslr_islr_numpy(x, B, fs, db=True)

    # --- Print data ---
    print(f"\n  {name}")
    print(f"  {'-' * 45}")
    print(f"  RMS bandwidth (Gabor)  : {beta_rms / 1e6:.3f} MHz")
    print(f"  Occupied BW (99%)      : {occupied_bw / 1e6:.3f} MHz")
    print(f"  PSLR                   : {pslr_db:.2f} dB")
    print(f"  ISLR                   : {islr_db:.2f} dB")

# ============================================================
# Shared helper: FFT-domain (fractional) delay
# ============================================================
def delay_signal(x, fs, delay_s, n_pad):
    """
    Noiseless, delayed copy of x using an ideal FFT phase-ramp delay.
    Zero-pads by n_pad samples first so the circular shift doesn't wrap
    around into the pulse itself. Returns an array of length len(x) + n_pad.
    """
    N = len(x) + n_pad
    x_padded = np.pad(x, (0, n_pad))
    X_f = fft(x_padded)
    freqs = fftfreq(N, 1 / fs)
    phase_shift = np.exp(-1j * 2 * np.pi * freqs * delay_s)
    return ifft(X_f * phase_shift)


# ============================================================
# Plot correlation comparison (single noise draw, illustrative SNR)
# ============================================================
def plot_correlation_comparison(signals_dict, snr_db, true_distance, fs, c,
                                 max_distance=MAX_DISTANCE_M, title_suffix=""):
    plt.figure()
    delay = (2 * true_distance) / c
    n_pad = int(np.ceil(2 * max_distance / c * fs))
    colors = ['blue', 'green', 'red']
    styles = ['-', '-', '-.']

    for idx, (name, tx_signal) in enumerate(signals_dict.items()):
        Ps = np.mean(np.abs(tx_signal) ** 2)
        noise_power = Ps * 10 ** (-snr_db / 10)

        rx_signal_clean = delay_signal(tx_signal, fs, delay, n_pad)

        noise_std = np.sqrt(noise_power / 2)
        complex_noise = (rng.normal(0, noise_std, len(rx_signal_clean)) +
                          1j * rng.normal(0, noise_std, len(rx_signal_clean)))
        rx_signal_single = rx_signal_clean + complex_noise

        correlation_single = np.correlate(rx_signal_single, tx_signal, mode='valid')

        time_corr = np.arange(len(correlation_single)) / fs
        plt.plot(time_corr * 1000, np.abs(correlation_single),
                  color=colors[idx % len(colors)],
                  linestyle=styles[idx % len(styles)],
                  linewidth=2,
                  label=name)

    plt.axvline(x=delay * 1000, color='black', linestyle=':', linewidth=2,
                label=f'True Delay ({delay * 1000:.4f} ms)')
    plt.title(f'Cross-Correlation Comparison{title_suffix} (SNR = {snr_db:.0f} dB)')
    plt.xlabel('Delay Time (ms)')
    plt.ylabel('Correlation Magnitude')
    plt.grid(True, linestyle='--', linewidth=0.6)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.savefig(f'correlation_comparison_{FILE_TAG}.png', bbox_inches='tight')


# ============================================================
# Vectorized matched filter bank
# ============================================================
def matched_filter_bank(rx_batch, tx_conj, max_lag):
    """
    Correlate a batch of received signals against a fixed reference at
    every integer lag 0..max_lag, vectorized over trials.

    rx_batch : (n_trials, len(tx) + max_lag) complex array
    tx_conj  : (len(tx),) complex array, = conj(reference waveform)
    returns  : (n_trials, max_lag + 1) complex correlation values
    """
    n_trials = rx_batch.shape[0]
    len_tx = tx_conj.shape[0]
    out = np.empty((n_trials, max_lag + 1), dtype=complex)
    for lag in range(max_lag + 1):
        window = rx_batch[:, lag:lag + len_tx]
        out[:, lag] = window @ tx_conj
    return out


# ============================================================
# Monte-Carlo ROC + RMSE (vectorized, chunked)
# ============================================================

from scipy.fft import next_fast_len

def monte_carlo_roc_rmse(tx_signal, snr_db, n_trials, true_distance, fs, name,
                         c=3e8, max_distance=MAX_DISTANCE_M, rng=rng,
                         chunk=MC_CHUNK, verbose=True):
    """
    Highly optimized Monte Carlo simulation. 
    Uses FFT for fast correlation and leverages the linearity of correlation 
    to avoid redundant calculations for the deterministic signal part.
    """
    delay = (2 * true_distance) / c
    max_lag = int(np.ceil(2 * max_distance / c * fs))
    true_lag = int(np.round(delay * fs))
    assert 0 <= true_lag <= max_lag, (
        f"{name}: true_distance ({true_distance} m) falls outside the "
        f"max_distance search window ({max_distance} m)."
    )

    Ps = np.mean(np.abs(tx_signal) ** 2)
    noise_power = Ps * 10 ** (-snr_db / 10)
    noise_std = np.sqrt(noise_power / 2)

    rx_clean = delay_signal(tx_signal, fs, delay, max_lag)
    rx_len = len(rx_clean)
    
    # -------------------------------------------------------------
    # FFT SETUP & PRECOMPUTATION
    # -------------------------------------------------------------
    # Optimal FFT length for speed (power of 2 or smooth number)
    N_fft = next_fast_len(rx_len)
    
    # Precompute FFT of TX (zero-padded and conjugated for cross-correlation)
    tx_padded = np.pad(tx_signal, (0, N_fft - len(tx_signal)))
    TX_f = np.conj(fft(tx_padded))

    # Precompute the exact, noiseless correlation ONCE
    RX_clean_f = fft(rx_clean, n=N_fft)
    clean_corr_full = ifft(RX_clean_f * TX_f)
    clean_corr = clean_corr_full[:max_lag + 1] # Extract valid lags
    
    assert np.argmax(np.abs(clean_corr)) == true_lag, (
        f"{name}: noiseless correlation peak is not at the expected delay "
        f"index -- indexing/arithmetic bug."
    )

    vals_noise = np.empty(n_trials)
    vals_sig = np.empty(n_trials)
    est_errors = np.empty(n_trials)

    done = 0
    while done < n_trials:
        bs = min(chunk, n_trials - done)

        # Generate complex noise
        noise = (rng.normal(0, noise_std, (bs, rx_len)) +
                 1j * rng.normal(0, noise_std, (bs, rx_len)))
        
        # 1. Forward FFT of the noise
        RX_noise_f = fft(noise, n=N_fft, axis=-1)
        
        # 2. Correlation of NOISE ONLY (Multiply in freq domain + IFFT)
        corr_noise_full = ifft(RX_noise_f * TX_f, axis=-1)
        corr_noise_valid = corr_noise_full[:, :max_lag + 1]
        
        # 3. Correlation of SIGNAL + NOISE (Using linearity: Corr(S+N) = Corr(S) + Corr(N))
        corr_sig_valid = clean_corr + corr_noise_valid

        # Extract values at true location
        vals_noise[done:done + bs] = np.abs(corr_noise_valid[:, true_lag])
        vals_sig[done:done + bs] = np.abs(corr_sig_valid[:, true_lag])

        # Parabolic peak interpolation
        abs_corr_sig = np.abs(corr_sig_valid)
        peak_idx = np.argmax(abs_corr_sig, axis=1)

        idx_center = np.clip(peak_idx, 1, abs_corr_sig.shape[1] - 2)
        idx_left   = idx_center - 1
        idx_right  = idx_center + 1

        batch_indices = np.arange(bs)
        y_center = abs_corr_sig[batch_indices, idx_center]
        y_left   = abs_corr_sig[batch_indices, idx_left]
        y_right  = abs_corr_sig[batch_indices, idx_right]

        denominator = y_left - 2 * y_center + y_right + 1e-12
        delta = 0.5 * (y_left - y_right) / denominator

        fractional_peak_idx = idx_center + delta
        est_errors[done:done + bs] = fractional_peak_idx / fs - delay

        done += bs

    y_true = np.concatenate([np.zeros(n_trials), np.ones(n_trials)])
    y_scores = np.concatenate([vals_noise, vals_sig])
    P_fa, P_d, _ = roc_curve(y_true, y_scores)

    rmse_time = np.sqrt(np.mean(est_errors ** 2))
    rmse_distance = rmse_time * c / 2
    if verbose:
        print(f"  {name:>16s}: RMSE = {rmse_distance:8.3f} m   "
              f"(SNR = {snr_db:+.1f} dB, N = {n_trials})")

    return P_fa, P_d, rmse_distance

def monte_carlo_roc_rmse_heavy(tx_signal, snr_db, n_trials, true_distance, fs, name,
                          c=3e8, max_distance=MAX_DISTANCE_M, rng=rng,
                          chunk=MC_CHUNK, verbose=True):
    """
    Single-range-cell detector ROC (score = |matched-filter output| at the
    exact true-range bin) plus peak-picking range RMSE, both estimated by
    Monte Carlo over independent noise realizations. Vectorized in chunks
    instead of a per-trial Python loop for speed.
    """
    delay = (2 * true_distance) / c
    max_lag = int(np.ceil(2 * max_distance / c * fs))
    true_lag = int(np.round(delay * fs))
    assert 0 <= true_lag <= max_lag, (
        f"{name}: true_distance ({true_distance} m) falls outside the "
        f"max_distance search window ({max_distance} m)."
    )

    Ps = np.mean(np.abs(tx_signal) ** 2)
    noise_power = Ps * 10 ** (-snr_db / 10)
    noise_std = np.sqrt(noise_power / 2)

    rx_clean = delay_signal(tx_signal, fs, delay, max_lag)
    tx_conj = np.conj(tx_signal)
    rx_len = len(rx_clean)

    # Self-check: with zero noise, the matched filter must peak exactly at
    # true_lag. If it doesn't, there's an indexing/arithmetic bug in the
    # delay or padding logic above -- catch it here, loudly, before burning
    # time on N_trials of Monte Carlo and reporting meaningless numbers.
    clean_corr = matched_filter_bank(rx_clean[None, :], tx_conj, max_lag)[0]
    assert np.argmax(np.abs(clean_corr)) == true_lag, (
        f"{name}: noiseless correlation peak is not at the expected delay "
        f"index -- there is an indexing/arithmetic bug in delay_signal / "
        f"matched_filter_bank, not a data problem."
    )

    vals_noise = np.empty(n_trials)
    vals_sig = np.empty(n_trials)
    est_errors = np.empty(n_trials)

    done = 0
    while done < n_trials:
        bs = min(chunk, n_trials - done)

        noise = (rng.normal(0, noise_std, (bs, rx_len)) +
                  1j * rng.normal(0, noise_std, (bs, rx_len)))
        rx_noise_only = noise
        rx_sig_noise = rx_clean[None, :] + noise

        corr_noise = matched_filter_bank(rx_noise_only, tx_conj, max_lag)
        corr_sig = matched_filter_bank(rx_sig_noise, tx_conj, max_lag)

        vals_noise[done:done + bs] = np.abs(corr_noise[:, true_lag])
        vals_sig[done:done + bs] = np.abs(corr_sig[:, true_lag])

        #peak_idx = np.argmax(np.abs(corr_sig), axis=1)
        #est_errors[done:done + bs] = peak_idx / fs - delay

        # 1. מציאת האינדקס השלם המקסימלי
        peak_idx = np.argmax(np.abs(corr_sig), axis=1)

        # 2. הגנה על אינדקסים קרובים לקצוות כדי למנוע שגיאות חריגה
        idx_center = np.clip(peak_idx, 1, corr_sig.shape[1] - 2)
        idx_left   = idx_center - 1
        idx_right  = idx_center + 1

        # 3. שליפת האמפליטודות של שלוש הנקודות סביב הפיק
        batch_indices = np.arange(bs)
        y_center = np.abs(corr_sig[batch_indices, idx_center])
        y_left   = np.abs(corr_sig[batch_indices, idx_left])
        y_right  = np.abs(corr_sig[batch_indices, idx_right])

        # 4. חישוב התיקון הפרבולי העשרוני (דלתא - תמיד בין 0.5- ל-0.5+)
        denominator = y_left - 2 * y_center + y_right + 1e-12
        delta = 0.5 * (y_left - y_right) / denominator

        # 5. חישוב מיקום הפיק הרציף והשגיאה בפועל
        fractional_peak_idx = idx_center + delta
        est_errors[done:done + bs] = fractional_peak_idx / fs - delay

        done += bs

    y_true = np.concatenate([np.zeros(n_trials), np.ones(n_trials)])
    y_scores = np.concatenate([vals_noise, vals_sig])
    P_fa, P_d, _ = roc_curve(y_true, y_scores)

    rmse_time = np.sqrt(np.mean(est_errors ** 2))
    rmse_distance = rmse_time * c / 2
    if verbose:
        print(f"  {name:>16s}: RMSE = {rmse_distance:8.3f} m   "
              f"(SNR = {snr_db:+.1f} dB, N = {n_trials})")

    return P_fa, P_d, rmse_distance


# ============================================================
# Ambiguity function
# ============================================================
def calculate_ambiguity_function(signal, fs, max_doppler, num_doppler_bins=101):
    """
    Woodward ambiguity function of `signal` against itself.
    Returns delays [s], dopplers [Hz], and |chi(delay, doppler)| (NOT yet
    normalized -- normalize before plotting if you want peak = 1 / 0 dB).
    """
    N = len(signal)
    t_local = np.arange(N) / fs
    dopplers = np.linspace(-max_doppler, max_doppler, num_doppler_bins)

    delay_len = 2 * N - 1
    ambiguity_matrix = np.zeros((num_doppler_bins, delay_len), dtype=complex)

    for i, fd in enumerate(dopplers):
        doppler_shifted_signal = signal * np.exp(1j * 2 * np.pi * fd * t_local)
        ambiguity_matrix[i, :] = np.correlate(doppler_shifted_signal, signal, mode='full')

    ambiguity_matrix = np.abs(ambiguity_matrix)
    delays = (np.arange(delay_len) - (N - 1)) / fs
    return delays, dopplers, ambiguity_matrix


def plot_ambiguity_function(delays, dopplers, ambiguity_matrix, title="Ambiguity Function",
                             floor_db=-40, xlim=(-15, 15), ylim=(-20000, 20000), save_name=None):
    """
    Normalized, dB-scale heatmap. A linear-scale plot of an ambiguity function
    shows essentially one bright spot (the mainlobe) and nothing else, because
    sidelobes typically sit tens of dB below the peak -- dB scaling is what
    actually makes the sidelobe / range-Doppler coupling structure visible,
    which is the whole point of comparing waveforms this way.
    """
    plt.figure()
    norm = ambiguity_matrix / np.max(ambiguity_matrix)
    af_db = 20 * np.log10(norm + 1e-12)
    af_db = np.clip(af_db, floor_db, 0)

    X, Y = np.meshgrid(delays * 1e6, dopplers)
    cp = plt.contourf(X, Y, af_db, levels=50, cmap='jet', vmin=floor_db, vmax=0)
    plt.colorbar(cp, label='Normalized Magnitude [dB]')

    plt.title(title)
    plt.xlabel(r'Delay [$\mu s$]')
    plt.ylabel('Doppler Shift [Hz]')
    plt.xlim(*xlim)
    plt.ylim(*ylim)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_name is not None:
        plt.savefig(save_name, bbox_inches='tight')


# ============================================================
# Main
# ============================================================
def main():
    # ------------------------------------------------------
    # 1. Load signals + create the reference chirp
    # ------------------------------------------------------
    k = B / T
    tx_chirp = np.exp(1j * np.pi * k * t ** 2)  # instantaneous freq sweeps 0 -> B

    with np.load(FILENAME) as data:
        tx_isac = data['s_nulled']
        tx_vouras = data['s_lin']
    print("Signals loaded.")

    # ------------------------------------------------------
    # Sanity check: do the loaded signals actually occupy the
    # band we're about to bandpass-filter them to? If the npz
    # was generated at a different fs, or as a baseband signal
    # centered at 0 Hz instead of swept over [0, B], filtering
    # to [0, B] would silently gut the real content and every
    # downstream ROC/RMSE number would be meaningless noise.
    # ------------------------------------------------------
    print("\n" + "=" * 55)
    print("Pre-filter spectral sanity check (expect ~ centered in [0, B])")
    print("=" * 55)
    for name, sig in [("Chirp", tx_chirp), ("ISAC", tx_isac), ("Vouras", tx_vouras)]:
        fc, bw, f_lo, f_hi = measure_occupied_band(sig, fs)
        flag = "" if (f_lo > -0.25 * B and f_hi < 1.25 * B) else "  <-- outside expected [0, B], check fs / convention!"
        print(f"  {name:>8s}: length={len(sig):5d}  "
              f"occupied [{f_lo/1e6:6.2f}, {f_hi/1e6:6.2f}] MHz  "
              f"(center {fc/1e6:6.2f} MHz, BW {bw/1e6:5.2f} MHz){flag}")
#
    # ------------------------------------------------------
    # 1.5. Diagnostics BEFORE filtering (Wideband)
    # ------------------------------------------------------
    print("\n" + "=" * 55)
    print("Diagnostics BEFORE filtering (Wideband signals)")
    print("=" * 55)
    analyze_signal("Chirp  (unfiltered)", tx_chirp, fs)
    analyze_signal("ISAC   (unfiltered)", tx_isac, fs)
    analyze_signal("Vouras (unfiltered)", tx_vouras, fs)
#
    # ------------------------------------------------------
    # 2. Bandpass filter [0, B] and renormalize to unit power
    # ------------------------------------------------------
    print("\n" + "=" * 55)
    print(f"Applying bandpass filter [0, {B/1e6:.0f} MHz] to all signals...")
    print("=" * 55)
#
    tx_chirp_f = bandpass_filter(tx_chirp, fs, 0, B)
    tx_isac_f = bandpass_filter(tx_isac, fs, 0, B)
    tx_vouras_f = bandpass_filter(tx_vouras, fs, 0, B)
#
    tx_chirp_f = tx_chirp_f / np.sqrt(np.mean(np.abs(tx_chirp_f) ** 2))
    tx_isac_f = tx_isac_f / np.sqrt(np.mean(np.abs(tx_isac_f) ** 2))
    tx_vouras_f = tx_vouras_f / np.sqrt(np.mean(np.abs(tx_vouras_f) ** 2))
#
    # ------------------------------------------------------
    # 3. Diagnostics AFTER filtering
    # ------------------------------------------------------
    print("\n" + "=" * 55)
    print("Diagnostics AFTER filtering")
    print("=" * 55)
    analyze_signal("Chirp  (filtered)", tx_chirp_f, fs)
    analyze_signal("ISAC   (filtered)", tx_isac_f, fs)
    analyze_signal("Vouras (filtered)", tx_vouras_f, fs)
#
    # ------------------------------------------------------
    # 4. Spectrum plot after filtering
    # ------------------------------------------------------
    freqs_c, S_c = hlp.spectrum(tx_chirp_f, fs, 2 ** 14)
    freqs_i, S_i = hlp.spectrum(tx_isac_f, fs, 2 ** 14)
    freqs_v, S_v = hlp.spectrum(tx_vouras_f, fs, 2 ** 14)
#
    plt.figure()
    plt.plot(freqs_c / 1e6, 20 * np.log10(np.abs(S_c) + 1e-80), label='Chirp', color='blue')
    plt.plot(freqs_i / 1e6, 20 * np.log10(np.abs(S_i) + 1e-80), label='ISAC', color='green')
    plt.plot(freqs_v / 1e6, 20 * np.log10(np.abs(S_v) + 1e-80), label='Vouras', color='red')
    plt.axvline(x=0, color='black', linestyle=':', linewidth=1)
    plt.axvline(x=B / 1e6, color='black', linestyle=':', linewidth=1,
                label=f'Filter band [0, {B/1e6:.0f} MHz]')
    plt.title("Power Spectrum AFTER bandpass filter [0, B]")
    plt.xlabel("Frequency [MHz]")
    plt.ylabel("Power [dB]")
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.grid(True, alpha=0.5)
    plt.savefig(f'power_spectrum_{FILE_TAG}.png', bbox_inches='tight')
#
    # ------------------------------------------------------
    # 5. ROC at the hard operating-point SNR
    # ------------------------------------------------------
    print(f"\nRunning ROC at SNR = {SNR_DB_ROC} dB ({N_TRIALS_ROC} trials each)...")
    P_fa_chirp, P_d_chirp, _ = monte_carlo_roc_rmse(
        tx_chirp_f, SNR_DB_ROC, N_TRIALS_ROC, TRUE_DISTANCE_M, fs, "Chirp")
    P_fa_isac, P_d_isac, _ = monte_carlo_roc_rmse(
        tx_isac_f, SNR_DB_ROC, N_TRIALS_ROC, TRUE_DISTANCE_M, fs, "ISAC")
    P_fa_vouras, P_d_vouras, _ = monte_carlo_roc_rmse(
        tx_vouras_f, SNR_DB_ROC, N_TRIALS_ROC, TRUE_DISTANCE_M, fs, "Vouras")
#
    plt.figure()
    plt.loglog(P_fa_chirp, P_d_chirp, linewidth=2.5, color='blue', label='Ideal LFM Chirp')
    plt.loglog(P_fa_isac, P_d_isac, linewidth=2.5, color='green', linestyle='-', label='ISAC Signal')
    plt.loglog(P_fa_vouras, P_d_vouras, linewidth=2.5, color='red', linestyle='-.', label='Vouras Signal')
#
    plt.title(f'ROC (filtered to [0, B], SNR = {SNR_DB_ROC} dB)')
    plt.xlabel('Probability of False Alarm ($P_{FA}$)')
    plt.ylabel('Probability of Detection ($P_D$)')
    min_pfa = 1 / N_TRIALS_ROC
    plt.xlim([min_pfa, 0.1])
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(f'roc_{FILE_TAG}.png', bbox_inches='tight')
#
    # ------------------------------------------------------
    # 6. Correlation comparison plot (illustrative SNR)
    # ------------------------------------------------------
    signals_to_compare = {
        'Ideal LFM Chirp': tx_chirp_f,
        'ISAC Signal': tx_isac_f,
        'Vouras Signal': tx_vouras_f
    }
    plot_correlation_comparison(signals_to_compare, SNR_DB_ILLUSTRATIVE, TRUE_DISTANCE_M, fs, c,
                                 title_suffix=" (filtered to [0, B])")
#
    # ------------------------------------------------------
    # 7. RMSE vs SNR sweep (with CRLB bounds & markers)
    # ------------------------------------------------------
    print("\n" + "=" * 55)
    print("RMSE vs SNR sweep (filtered signals)...")
    print("=" * 55)
#
    rmse_results = {name: np.zeros(len(SNR_SWEEP_DB)) for name in signals_to_compare}
    crlb_results = {name: np.zeros(len(SNR_SWEEP_DB)) for name in signals_to_compare}
#
    # Pre-calculate CRLB for each signal
    for name, sig in signals_to_compare.items():
        beta_rms_val = compute_beta_rms(sig, fs)
        N_sig = len(sig)
        for snr_idx, snr_val in enumerate(SNR_SWEEP_DB):
            snr_linear = 10 ** (snr_val / 10)
            # CRLB for time delay variance: var(tau) >= 1 / ((2*pi*beta_rms)^2 * 2 * E/N0)
            # where E/N0 = N_sig * snr_linear
            crlb_tau = 1 / (2 * np.pi * beta_rms_val * np.sqrt(2 * N_sig * snr_linear))
            crlb_results[name][snr_idx] = (c / 2) * crlb_tau
#
    for snr_idx, snr_val in enumerate(SNR_SWEEP_DB):
        print(f"\n--- SNR = {snr_val} dB ({snr_idx + 1}/{len(SNR_SWEEP_DB)}) ---")
        for name, sig in signals_to_compare.items():
            _, _, rmse_dist = monte_carlo_roc_rmse(
                sig, snr_val, N_TRIALS_SWEEP, TRUE_DISTANCE_M, fs, name, verbose=True)
            rmse_results[name][snr_idx] = rmse_dist
#
    # Append this run's (Signal, SNR_dB, RMSE_m) rows to the results CSV.
    # Existing content in the file is preserved -- this only adds rows.
    append_rmse_to_csv(RMSE_CSV_FILENAME, SNR_SWEEP_DB, rmse_results)
#
    plt.figure()
    
    # Setup markers and colors mapping
    style_map = {
        'Ideal LFM Chirp': {'color': 'blue', 'marker': 'o', 'linestyle': '-'},
        'ISAC Signal':     {'color': 'green', 'marker': '^', 'linestyle': '-'},
        'Vouras Signal':   {'color': 'red', 'marker': 's', 'linestyle': '-.'}
    }
#
    for name in signals_to_compare.keys():
        cfg = style_map[name]
        
        # Plot simulated RMSE with markers every 20 points
        plt.semilogy(SNR_SWEEP_DB, rmse_results[name],
                     marker=cfg['marker'], markevery=20, markersize=8,
                     linewidth=2.2, color=cfg['color'], linestyle=cfg['linestyle'], 
                     label=f'{name} (Simulated)')
                     
        # Plot theoretical CRLB
        plt.semilogy(SNR_SWEEP_DB, crlb_results[name],
                     marker='', linewidth=2, color=cfg['color'], linestyle=':', 
                     alpha=0.8, label=f'{name} (CRLB)')
#
    plt.title('Range Estimation RMSE vs. SNR (filtered to [0, B])\nwith Cramér-Rao Lower Bound')
    plt.xlabel('SNR [dB]')
    plt.ylabel('RMSE [meters] (log scale)')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend(bbox_to_anchor=(0.5, -0.25), loc='upper center', ncol=2)
    plt.savefig(f'rmse_vs_snr_{FILE_TAG}.png', bbox_inches='tight')

    # ------------------------------------------------------
    # 8. Ambiguity functions
    # ------------------------------------------------------
    print("\n" + "=" * 55)
    print("Calculating Ambiguity Functions...")
    print("=" * 55)

    MAX_DOPPLER = 50e3

    delays_c, dopplers_c, af_chirp = calculate_ambiguity_function(tx_chirp_f, fs, max_doppler=MAX_DOPPLER)
    plot_ambiguity_function(delays_c, dopplers_c, af_chirp, title="Ambiguity: LFM Chirp",
                             save_name=f'ambiguity_chirp_{FILE_TAG}.png')

    delays_i, dopplers_i, af_isac = calculate_ambiguity_function(tx_isac_f, fs, max_doppler=MAX_DOPPLER)
    plot_ambiguity_function(delays_i, dopplers_i, af_isac, title="Ambiguity: Proposed Method (871)",
                             save_name=f'ambiguity_proposed_{FILE_TAG}.png')

    delays_v, dopplers_v, af_vouras = calculate_ambiguity_function(tx_vouras_f, fs, max_doppler=MAX_DOPPLER)
    plot_ambiguity_function(delays_v, dopplers_v, af_vouras, title="Ambiguity: Vouras Method",
                             save_name=f'ambiguity_vouras_{FILE_TAG}.png')

    plt.show()


if __name__ == "__main__":
    main()