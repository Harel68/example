# 2
import copy 
iterations = 50000
phi = torch.tensor(phi_start, dtype=torch.float64, requires_grad=True)

# Check that phi has the correct shape
if phi.shape != (N,):
    raise ValueError(f"Expected phi to have shape ({N},), but got {phi.shape}")

lr = 0.0264
beta_smooth = 0.055
beta_norm = 0.1254
beta_pslr = 0.0518
beta_islr = 0.3728
beta_div1 = 0.0536
beta_div2 = 1.3168
beta_nulls = 1

#norm_norm =1 #/1260.7799906978673
#norm_div1 = 1
#norm_div2 = 1
#norm_nulls =1 #/43938.27301337049
#norm_pslr = 1 #/0.048468021298781874
#norm_islr = 1 #/1.2743022040058474
#norm_smooth =1 #/382.5315325028863

# 52 Nulls After Pareto
norm_norm =1/25811045407.82771
norm_div1 =1/0.041543193111782735
norm_div2 =1/0.02537848203491288
norm_nulls =1/38522.06506630093
norm_pslr =1/0.0089702122459475
norm_islr =1/0.9662882667533577
norm_smooth =1/4601662917.650098

# one null:
#norm_norm =1/12.377391138907695
#norm_div1 = 0
#norm_div2 = 0
#
#norm_nulls =1/0.46179487055553126
#norm_pslr =1/0.04657709046394562
#norm_islr =1/0.11674486206525744
#norm_smooth =1/3.3783233686063587

#
#norm_norm =1/1494.5767177085593
#
#norm_nulls =1/54106.41768790252
#norm_pslr =1/0.05301482476885538
#norm_islr =1/1.0654821897503115
#norm_smooth =1/58.601620109531225
#

optimizer = torch.optim.Adam([phi], lr=lr)
print(f"Starting Multi-Null Optimization ({iterations} iterations)...")
print(f"Saving best model based on Minimum Total Loss (Energy + Regularization)")

loss_history = []


best_loss = float('inf') 
best_phi = None
best_epoch = 0

for i in range(iterations):
    
    correction_phasor = torch.complex(torch.cos(phi), torch.sin(phi))
    s_transmit = s_base * correction_phasor
    
   
    spectral_vals = torch.matmul(steering_matrix, s_transmit)
    energies = torch.abs(spectral_vals)**2
    
    
    loss_nulls = beta_nulls * torch.sum(energies) *  norm_nulls
    
    diff_phi = phi[1:] - phi[:-1]
    loss_smooth = beta_smooth * torch.sum(diff_phi**2) * norm_smooth
    
    
    loss_norm = beta_norm * torch.sum(phi**2) * norm_norm

    if beta_div1 > 0 or beta_div2 > 0:
        integrals1 = [
            (1/((60*10**-6)**2))*torch.trapezoid(z[:, k] * correction_phasor * t, x=t) 
            for k in range(z.shape[1])
        ]
        
        loss_div1 = beta_div1 * sum([torch.abs(val)**2 for val in integrals1])*norm_div1


        integrals2 = [
            (1/((60*10**-6)**3))*torch.trapezoid(z[:, k] * correction_phasor * (t**2), x=t) 
            for k in range(z.shape[1])
        ]
        loss_div2 = beta_div2 * sum([torch.abs(val)**2 for val in integrals2])*norm_div2
    else:
        loss_div1 = 0
        loss_div2 = 0
    
    mf_db, pslr, islr = calculate_mf_pslr_islr_torch(s_transmit, False)

    
    loss_pslr = beta_pslr * pslr*norm_pslr
    loss_islr = beta_islr * islr *norm_islr



    loss = loss_norm  + loss_div1 + loss_div2  + loss_nulls + loss_pslr + loss_islr + loss_smooth
    #loss = torch.max(torch.stack([loss_norm, loss_div1, loss_div2, loss_nulls, loss_pslr, loss_islr, loss_smooth]))

    
    if loss.item() < best_loss:
        best_loss = loss.item()
        best_phi = phi.clone() 
        best_epoch = i
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    loss_history.append(loss.item())
    
    
    if i % 1000 == 0:
        print(f"Iter {i}: Total Loss = {loss.item():.6f}")
       
        max_depth = 10 * np.log10(torch.max(energies).item() + 1e-40)
        print(f"   Worst Null Depth: {max_depth:.2f} dB")

print("\n--- Optimization Finished ---")
print(f"Restoring best model from Epoch {best_epoch} (Total Loss: {best_loss:.6f})")



with torch.no_grad():
    phi.copy_(best_phi)



final_spectral = torch.matmul(steering_matrix, s_base * torch.complex(torch.cos(phi), torch.sin(phi)))
final_energies = torch.abs(final_spectral)**2
print("Null Depths in Selected Model:")
for k, f in enumerate(null_freqs):

    e_db = 10 * np.log10(final_energies[k].item())
    print(f"Freq {f/1e6} MHz: {e_db:.2f} dB")
