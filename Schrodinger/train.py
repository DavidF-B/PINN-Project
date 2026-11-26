import torch
import torch.nn as nn
import matplotlib.pyplot as plt

Run = 1

seed = 42
torch.manual_seed(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Utilisation du matériel : {device}")


# --- HYPERPARAMETERS ---
x_lb, x_ub = -5, 5
t_lb, t_ub = 0, torch.pi/2
N_init = 50
N_b = 50
N_f = 20000
epochs = 50000
lr = 1e-3


# --- DATA TRAIN ---

# --- Collocation points ---

x_points_init = x_lb + (x_ub-x_lb)*torch.rand(N_init)
training_points_init = torch.stack((torch.zeros_like(x_points_init),x_points_init), dim =-1).to(device)


t_points_boundary = t_ub*torch.rand(N_b)
training_points_boundary_left = torch.stack((t_points_boundary, x_lb + torch.zeros_like(t_points_boundary)), dim =-1).to(device)
training_points_boundary_left.requires_grad_(True)


training_points_boundary_right = torch.stack((t_points_boundary, x_ub + torch.zeros_like(t_points_boundary)), dim =-1).to(device)
training_points_boundary_right.requires_grad_(True)


x_points_domain = x_lb + (x_ub-x_lb)*torch.rand(N_f)
t_points_domain = t_ub*torch.rand(N_f)
training_points_domain = torch.stack((t_points_domain,x_points_domain), dim = -1).to(device)
training_points_domain.requires_grad_(True)


# --- Initial values data ---

def sech(x):
    return 1/torch.cosh(x)

h_0 = 2*sech(x_points_init).reshape(-1,1).to(device)


# --- NETWORK DEFINITION ---

class PINN(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(2,100)
        self.linear2 = nn.Linear(100,100)
        self.linear3 = nn.Linear(100,100)
        self.linear4 = nn.Linear(100,100)
        self.linear5 = nn.Linear(100,2)
        self.tanh = nn.Tanh()

    def forward(self, X):
        X_norm = torch.cat((2*(X[:, 0:1] - t_lb)/(t_ub - t_lb) - 1,
               2*(X[:, 1:2] - x_lb)/(x_ub - x_lb) - 1), dim=1)
        return self.linear5(
            self.tanh(self.linear4(
                self.tanh(self.linear3(
                    self.tanh(self.linear2(
                        self.tanh(self.linear1(X_norm)))))))))


# --- MODEL INSTANTIATION ---

model = PINN().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr = lr)

loss_tot_history = []
loss_init_history = []
loss_boundary_history = []
loss_domain_history = []


# --- TRAINING ---

for epoch in range(epochs):

    optimizer.zero_grad()

    init_pred = model(training_points_init)
    left_boundary_pred = model(training_points_boundary_left)
    right_boundary_pred = model(training_points_boundary_right)
    domain_pred = model(training_points_domain)


    # Domain Loss

    u = domain_pred[:,0:1] # real part
    v = domain_pred[:,1:2] # imaginary part

    grad_u = torch.autograd.grad(outputs= u, inputs=training_points_domain, 
                                grad_outputs=torch.ones_like(u), create_graph=True)[0]

    grad_v = torch.autograd.grad(outputs = v, inputs=training_points_domain, 
                                grad_outputs=torch.ones_like(v), create_graph=True)[0]

    u_t, u_x = grad_u[:,0:1], grad_u[:,1:2]
    v_t, v_x = grad_v[:,0:1], grad_v[:,1:2]

    u_xx = torch.autograd.grad(outputs = u_x, inputs=training_points_domain, 
                                grad_outputs=torch.ones_like(u_x), 
                                create_graph=True)[0][:,1:2]

    v_xx = torch.autograd.grad(outputs = v_x, inputs=training_points_domain, 
                                grad_outputs=torch.ones_like(v_x), 
                                create_graph=True)[0][:,1:2]

    
    res_domain = (-v_t + 0.5*u_xx + u**3 + v**2*u)**2 + (u_t + 0.5*v_xx + u**2*v + v**3)**2

    domain_loss = torch.mean(res_domain)


    # Boundary Loss

    # Derivative Left part

    u_bound_left = left_boundary_pred[:,0:1]
    v_bound_left = left_boundary_pred[:,1:2]

    u_x_left = torch.autograd.grad(outputs=u_bound_left, inputs=training_points_boundary_left,
                              grad_outputs=torch.ones_like(u_bound_left), 
                              create_graph=True)[0][:,1:2]

    v_x_left = torch.autograd.grad(outputs=v_bound_left, inputs=training_points_boundary_left,
                              grad_outputs=torch.ones_like(v_bound_left), 
                              create_graph=True)[0][:,1:2]

    # Derivative Right part

    u_bound_right = right_boundary_pred[:,0:1]
    v_bound_right = right_boundary_pred[:,1:2]
    
    u_x_right = torch.autograd.grad(outputs=u_bound_right, inputs=training_points_boundary_right,
                                  grad_outputs=torch.ones_like(u_bound_right), 
                                  create_graph=True)[0][:,1:2]
    
    v_x_right = torch.autograd.grad(outputs=v_bound_right, inputs=training_points_boundary_right,
                                  grad_outputs=torch.ones_like(v_bound_right), 
                                  create_graph=True)[0][:,1:2]

    # Mean square derivative

    res_boundary_derivative = (u_x_right-u_x_left)**2 + (v_x_right-v_x_left)**2

    loss_boundary_derivative = torch.mean(res_boundary_derivative)


    # Total boundary loss

    res_boundary = (u_bound_right-u_bound_left)**2 + (v_bound_right-v_bound_left)**2

    loss_boundary_intermediate = torch.mean(res_boundary)

    boundary_loss = loss_boundary_derivative + loss_boundary_intermediate


    # Loss Initial State

    u_0 = init_pred[:,0:1]
    v_0 = init_pred[:,1:2]

    res_init = (u_0 - h_0)**2 + v_0**2

    init_loss = torch.mean(res_init)

    # Total Loss 

    total_loss = domain_loss + boundary_loss + init_loss

    # History update

    loss_domain_history.append(domain_loss.item())
    loss_boundary_history.append(boundary_loss.item())
    loss_init_history.append(init_loss.item())
    loss_tot_history.append(total_loss.item())


    # Backpropagation

    total_loss.backward()

    optimizer.step()


    if (epoch+1) % 500 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Loss Totale: {total_loss.item():.6f} | Loss BC: {boundary_loss.item():.6f} | Loss domain: {domain_loss.item():.6f} | Loss init: {init_loss.item():.6f}")


    if (epoch+1) % 5000 == 0:
        torch.save(model.state_dict(), f"pinn_schrodinger_Run_{Run}.pt")

torch.save(model.state_dict(), f"pinn_schrodinger_Run_{Run}.pt")
print(f"Modèle sauvegardé sous 'pinn_schrodinger_Run_{Run}.pt'")

# --- TRACÉ DE LA LOSS ---
plt.figure(figsize=(8, 5))
plt.plot(loss_tot_history, label="Loss Totale", color="black", linewidth=2)
plt.plot(loss_boundary_history, label="Loss Bords", color="blue", linestyle="--")
plt.plot(loss_domain_history, label="Loss Domaine", color="red", linestyle="--")
plt.plot(loss_init_history, label="Loss Etat Initial", color="green", linestyle="--")

plt.yscale('log')
plt.xlabel("Epochs")
plt.ylabel("Loss (Échelle log)")
plt.title("Évolution des pertes pendant l'entraînement du PINN")
plt.legend()
plt.grid(True, which="both", linestyle=":", alpha=0.6)
plt.savefig(f"Evolution_de_la_loss_schrodinger_Run_{Run}.png")
plt.show()











    
