from version1 import getphi
phi_start =  torch.tensor(getphi(null_freqs), dtype=torch.float64, requires_grad=True)
phi_start = phi_start.squeeze()

s_lin = s_base * torch.exp(1j * phi_start)
