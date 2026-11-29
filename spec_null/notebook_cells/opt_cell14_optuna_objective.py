# Bullet Proof !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

import optuna
import torch
import numpy as np

def objective(trial):
    # ==========================================
    # 1. Hyperparameter Search (Main Objectives Only)
    # ==========================================
    
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    beta_smooth = trial.suggest_float("beta_smooth", 1e-2, 1e2, log=True)
    beta_norm = trial.suggest_float("beta_norm", 1e-2, 1e2, log=True)
    beta_pslr = trial.suggest_float("beta_pslr", 1e-2, 1e2, log=True)
    beta_islr = trial.suggest_float("beta_islr", 1e-2, 1e2, log=True)
    beta_div1 = trial.suggest_float("beta_div1", 1e-2, 1e2, log=True)
    beta_div2 = trial.suggest_float("beta_div2", 1e-2, 1e2, log=True)
    beta_nulls = trial.suggest_float("beta_nulls", 1e-2, 1e2, log=True)
    


    


    # ==========================================
    # 2. Variables and Normalization Constants Setup
    # ==========================================
    phi_start = torch.zeros(N, dtype=torch.float64, requires_grad=True)
    phi = torch.tensor(phi_start, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([phi], lr=lr)
    
    norm_norm =1/25811045407.82771
    norm_div1 =1/0.041543193111782735
    norm_div2 =1/0.02537848203491288
    norm_nulls =1/38522.06506630093
    norm_pslr =1/0.0089702122459475
    norm_islr =1/0.9662882667533577
    norm_smooth =1/4601662917.650098

    best_loss = float('inf') 
    best_phi = None

    # ==========================================
    # 3. Optimization Loop (Gradient Descent)
    # ==========================================
    for i in range(5000):
        correction_phasor = torch.complex(torch.cos(phi), torch.sin(phi))
        s_transmit = s_base * correction_phasor
        
        spectral_vals = torch.matmul(steering_matrix, s_transmit)
        energies = torch.abs(spectral_vals)**2
        
        loss_nulls = beta_nulls * torch.sum(energies) * norm_nulls
        
        diff_phi = phi[1:] - phi[:-1]
        loss_smooth = beta_smooth * torch.sum(diff_phi**2) * norm_smooth
        loss_norm = beta_norm * torch.sum(phi**2) * norm_norm

        # Using t_norm (normalized time vector) to prevent numerical 
        # underflow issues during backpropagation.
        if beta_div1 > 0 or beta_div2 > 0:
            integrals1 = [
                torch.trapezoid(z[:, k] * correction_phasor * t_norm, x=t_norm) 
                for k in range(z.shape[1])
            ]
            loss_div1 = beta_div1 * sum([torch.abs(val)**2 for val in integrals1]) * norm_div1

            integrals2 = [
                torch.trapezoid(z[:, k] * correction_phasor * (t_norm**2), x=t_norm) 
                for k in range(z.shape[1])
            ]
            loss_div2 = beta_div2 * sum([torch.abs(val)**2 for val in integrals2]) * norm_div2
        else:
            loss_div1 = 0
            loss_div2 = 0
        
        # Calculate sidelobe objectives (in linear scale for stable gradients)
        _, pslr, islr = calculate_mf_pslr_islr_torch(s_transmit, db=False)
        loss_pslr = beta_pslr * pslr * norm_pslr
        loss_islr = beta_islr * islr * norm_islr

        # Total weighted and normalized loss
        loss = loss_nulls + loss_pslr + loss_islr + loss_norm + loss_div1 + loss_div2 + loss_smooth
        
        # Track and checkpoint the best model
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_phi = phi.clone() 
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    # ==========================================
    # 4. Extracting Results for Optuna (in dB)
    # ==========================================
    with torch.no_grad():
        # Evaluate using the best phase found, avoiding end-of-run gradient spikes
        best_phasor = torch.complex(torch.cos(best_phi), torch.sin(best_phi))
        s_best = s_base * best_phasor
        
        # Calculate actual nulls energy and convert to dB
        # Think about 10^-50 + 10^1.
        best_spectral = torch.matmul(steering_matrix, s_best)
        final_null_energy_lin = torch.sum(torch.abs(best_spectral)**2).item()
        final_null_db = 10 * np.log10(final_null_energy_lin + 1e-20)

        # Calculate PSLR and ISLR directly in dB 
        # (db=True prevents scale disparity and forces a proper Pareto frontier in NSGA-II)
        _, final_pslr_db, final_islr_db = calculate_mf_pslr_islr_torch(s_best, db=True)

    # Return the true dB values for Optuna to minimize
    return final_null_db, final_pslr_db.item(), final_islr_db.item()


# Run the study with 1000 evolutionary trials
study = optuna.create_study(
    directions=["minimize", "minimize", "minimize"],
    sampler=optuna.samplers.NSGAIISampler(population_size=2)
)
study.optimize(objective, n_trials=2)