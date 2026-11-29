# יצירת וקטור רנדומלי בטווח [15 ,15-]
#phi_start = (30 * torch.rand(600, dtype=torch.float64) - 15).detach().requires_grad_(True)
phi_start = torch.zeros(N, dtype=torch.float64, requires_grad=True)
#print("initial_phi_shape:", phi_start.shape)

s_lin = s_base * torch.exp(1j * phi_start)

