#Extracting parameters to simulation_results.npz

filename = 'simulation_results.npz'

np.savez(filename, 
         time=t, 
         s_nulled=s_final_np,
         Fs = Fs, 
         freqs= freqs,
         S_orig_norm = S_orig_norm,
         T=T,
         s_lin = s_lin.detach().numpy()
         )

print(f"Success! Saved everything to '{filename}'")