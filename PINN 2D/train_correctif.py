import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import numpy as np
import random



eps = 0.001
lr = 1e-3
epochs = 30000
N_r = 129
N_bc = 70
N_bl = 50
shift = -1.0
scale = 1000.0

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

def q_eps(y):
    return (1-torch.exp((y-1)/eps))/(1-torch.exp(torch.tensor(-2/eps)))


class PINN(nn.Module):

    def __init__(self, shift = shift, scale = scale):
        super().__init__()
        self.shift = shift
        self.scale = scale
        self.linear1 = nn.Linear(2,20)
        self.linear2 = nn.Linear(20,20)
        self.linear3 = nn.Linear(20,1)
        self.tanh = nn.Tanh()

    def forward(self,x):
        x_coord = x[:,0:1]
        y_coord = x[:,1:2]

        y_transf = self.scale*(y_coord + self.shift)

        x_transf = torch.cat((x_coord,y_transf),dim=1)
        x_transf = self.tanh(self.linear1(x_transf))
        x_transf = self.tanh(self.linear2(x_transf))
        x_transf = self.linear3(x_transf)
        return x_transf


# Boundary Loss
coord_add = torch.linspace(-1,1-10*eps,N_bc).unsqueeze(1)
coord_bl = torch.linspace(1-10*eps,1,N_bl).unsqueeze(1)
# we want more points in the boundary layer
coord_aug = torch.cat((coord_add,coord_bl),axis=0)
coord_full = torch.linspace(-1,1,N_bc).unsqueeze(1)
vec_bc_neg = torch.full_like(coord_add,-1)
vec_bc_pos = torch.full_like(coord_add,1)
ones_side = torch.ones_like(coord_aug)

# Clockwise numbering of the rectangle's sides, starting from the top
x_bc_1 = torch.cat((coord_full,vec_bc_pos),dim = 1)
x_bc_2 = torch.cat((ones_side, coord_aug), dim = 1)
x_bc_3 = torch.cat((coord_full,vec_bc_neg),dim = 1)
x_bc_4 = torch.cat((-ones_side,coord_aug),dim = 1)

u_bc_1 = torch.zeros_like(coord_full)
u_bc_2 = q_eps(x_bc_2[:,1:2])
u_bc_3 = coord_full
u_bc_4 = -q_eps(x_bc_4[:,1:2])



# Points inside the domain

# we want collocation points specifically inside the boundary layer
x_bl_grid = torch.meshgrid(torch.linspace(-1+1e-2,1-1e-2,N_bl),
                          torch.linspace(1-10*eps,1-1e-2*eps,N_bl)
                          , indexing="ij")
x_bl = torch.stack(x_bl_grid,dim=-1) 
x_bl = x_bl.reshape(-1,2)

x_r_prime_grid = torch.meshgrid(torch.linspace(-1+1e-2,1-1e-2,N_r),
                          torch.linspace(-1+1e-2,1-1e-2,N_r), indexing="ij")
x_r_prime = torch.stack(x_r_prime_grid,dim=-1) 
x_r_prime = x_r_prime.reshape(-1,2)

x_r = torch.cat((x_r_prime,x_bl),dim=0)

x_r.requires_grad_(True)

# Instanciation du modèle

model = PINN()

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr = lr)

loss_tot_history = []
loss_bc_history = []
loss_domain_history = []

def u(x):
    return x[:, 0:1] + model(x)

scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3000, gamma=0.5)

for epoch in range(epochs):

    optimizer.zero_grad()

    # Forward Pass
    u_bc_pred_1 = u(x_bc_1)
    u_bc_pred_2 = u(x_bc_2)
    u_bc_pred_3 = u(x_bc_3)
    u_bc_pred_4 = u(x_bc_4)
    u_r_pred = u(x_r)

    # Boundary Loss computation

    loss_bc = torch.mean((u_bc_pred_1-u_bc_1)**2) + torch.mean((u_bc_pred_2-u_bc_2)**2) + torch.mean((u_bc_pred_3-u_bc_3)**2) + torch.mean((u_bc_pred_4-u_bc_4)**2)

    # Domain Loss computation

    grad_u = torch.autograd.grad(inputs=x_r,outputs=u_r_pred,
                                 grad_outputs=torch.ones_like(u_r_pred), 
                                 create_graph=True)[0]

    du_dx, du_dy = grad_u[:,0:1], grad_u[:,1:2]

    d2u_dx2 = torch.autograd.grad(inputs = x_r, 
                                  outputs = du_dx,
                                  grad_outputs=torch.ones_like(du_dx),
                                  create_graph=True)[0][:,0:1]
    
    d2u_dy2 = torch.autograd.grad(inputs = x_r, 
                                  outputs = du_dy,
                                  grad_outputs=torch.ones_like(du_dy),
                                  create_graph=True)[0][:,1:2]

    delta_u = d2u_dx2 + d2u_dy2

    residual = -eps*delta_u + du_dy
    loss_domain = torch.mean(residual**2)

    loss_tot = loss_domain + loss_bc

    loss_bc_history.append(loss_bc.item())
    loss_domain_history.append(loss_domain.item())
    loss_tot_history.append(loss_tot.item())

    loss_tot.backward()

    optimizer.step()

    scheduler.step()

    if (epoch+1) % 500 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] - Loss Totale: {loss_tot.item():.6f} | Loss BC: {loss_bc.item():.6f} | Loss R: {loss_domain.item():.6f}")
        terms = [torch.mean((p - t)**2).item() for p, t in
                zip((u_bc_pred_1, u_bc_pred_2, u_bc_pred_3, u_bc_pred_4),
                 (u_bc_1, u_bc_2, u_bc_3, u_bc_4))]
        print(f"BC haut: {terms[0]:.4f} | droite: {terms[1]:.4f} | bas: {terms[2]:.4f} | gauche: {terms[3]:.4f}")


torch.save(model.state_dict(), f"pinn_2D_correctif_scheduler_eps_{eps}_shift_{shift}_scale_{scale}.pt")
print(f"Modèle sauvegardé sous 'pinn_2D_correctif_scheduler_eps_{eps}_shift_{shift}_scale_{scale}.pt'")

# --- TRACÉ DE LA LOSS ---
plt.figure(figsize=(8, 5))
plt.plot(loss_tot_history, label="Loss Totale (L)", color="black", linewidth=2)
plt.plot(loss_bc_history, label="Loss Bords (L_u)", color="blue", linestyle="--")
plt.plot(loss_domain_history, label="Loss Domaine (L_r)", color="red", linestyle="--")

plt.yscale('log')
plt.xlabel("Epochs")
plt.ylabel("Loss (Échelle log)")
plt.title("Évolution des pertes pendant l'entraînement du PINN")
plt.legend()
plt.grid(True, which="both", linestyle=":", alpha=0.6)
plt.savefig(f"Evolution_de_la_loss_2D_correctif_scheduler_eps={eps}_shift_{shift}_scale_{scale}.png")
plt.show()





