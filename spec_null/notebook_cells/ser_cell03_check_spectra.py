# Checking that the signals are really the signals.
# We will observe the non-normalized signals for better comparison.
freqs_nulled, S_nulled = hlp.spectrum(s_nulled, Fs, 2**14)
S_nulled_db = 20*np.log10(np.abs(S_nulled)/np.max(np.abs(S_nulled)) + 1e-80)

freqs, S_lin = hlp.spectrum(s_lin, Fs, 2**14)
S_linear_db = 20*np.log10(np.abs(S_lin)/np.max(np.abs(S_lin))+1e-80)


plt.figure()

plt.plot(freqs/1e6, S_orig_norm, label='Original LFM', color='blue') # original signal
plt.plot(freqs/1e6, S_linear_db, label='Linearized Solution', color='red')
plt.plot(freqs/1e6, S_nulled_db, label='Optimized Signal', color='green', alpha=0.7) # optimized signal


plt.title("Normalized Power Spectrum [dB]")
plt.xlabel("Frequency [MHz]")
plt.ylabel("Power [dB]")

plt.legend(loc='lower right', fontsize=6)
plt.grid(True, alpha=0.5)
#plt.xlim(-0.5, 0.5)
#plt.ylim(-78, 5)
plt.tight_layout()
plt.savefig("comparasion_spectra_test", dpi=1200)
plt.show()