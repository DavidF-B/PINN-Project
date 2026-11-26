import scipy.io
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

Run = 1

# --- HYPERPARAMETERS ---

x_lb, x_ub = -5, 5
t_lb, t_ub = 0, torch.pi/2

# --- DATA TEST ---

data = scipy.io.loadmat('NLS.mat')

Nt = data['tt'].shape[1]
Nx = data['x'].shape[1]


t = data['tt'].squeeze()
x = data['x'].squeeze()
test_grid = np.meshgrid(t,x,indexing='xy')
test_points = np.stack(test_grid, axis=-1).reshape(-1,2)
test_points = torch.tensor(test_points, dtype=torch.float32)

u_exact = np.real(data['uu'])
v_exact = np.imag(data['uu'])


h_norm_exacte = np.sqrt(u_exact**2 + v_exact**2)

# --- MODEL ---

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

model = PINN()
model.load_state_dict(torch.load(f"pinn_schrodinger_Run_{Run}.pt", map_location=torch.device("cpu"), weights_only=True))
model.eval()

with torch.no_grad():
    h_pred = model(test_points)


u_pred = h_pred[:,0].numpy()
v_pred = h_pred[:,1].numpy()

h_norm_pred = np.sqrt(u_pred**2 + v_pred**2)



# --- L2 AND MAX ERROR ---

u_exact_flat = u_exact.flatten()
v_exact_flat = v_exact.flatten()

L2_rel_error = np.sqrt(np.sum((u_exact_flat-u_pred)**2 + (v_exact_flat-v_pred)**2)) / np.sqrt(np.sum(u_exact_flat**2 + v_exact_flat**2))
max_error = np.max(np.sqrt((u_exact_flat-u_pred)**2 + (v_exact_flat-v_pred)**2))

print(f"Relative error for the L2 norm : {L2_rel_error:.4f}")
print(f"Maximal absolute error : {max_error:.4f}")


# --- HEATMAPS ---

h_norm_pred = h_norm_pred.reshape(Nx, Nt)

err_abs_heatmap = np.abs(h_norm_exacte - h_norm_pred)

print(f"Relative error on the module for the L2 norm:{np.linalg.norm(h_norm_exacte - h_norm_pred) / np.linalg.norm(h_norm_exacte)}")
print(f"Maximal absolute error on the module :{np.max(np.abs(h_norm_exacte - h_norm_pred))}")

fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)

vmax = max(h_norm_exacte.max(), h_norm_pred.max())
levels_sol = np.linspace(0, vmax, 51)

for ax, Z, title, levels in zip(
    axs,
    [h_norm_exacte, h_norm_pred, err_abs_heatmap],
    ["Reference solution |h|", "PINN |h|", r"$||h|-|\hat{h}||$"],
    [levels_sol, levels_sol, 50],
):
    c = ax.contourf(t, x, Z, levels=levels, cmap="viridis")
    fig.colorbar(c, ax=ax, pad=0.03)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("t")
    ax.set_ylabel("x")

plt.suptitle(
    "Heatmaps Comparison of the reference and reconstructed Schrödinger solutions", fontsize=14, fontweight="bold"
)

plt.savefig(
    f"Heatmaps_PINN_Ref_Schrodinger_Run_{Run}.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# --- COMPARISON AT SEVERAL INSTANTS ---

# t = 0.59

t1 = 0.59
index1 = np.argmin(np.abs(t - t1)) 
h_exact_1 = h_norm_exacte[:,index1]
h_predict_1 = h_norm_pred[:,index1]

plt.plot(x, h_exact_1, '--', color = 'blue', label ="Reference solution")
plt.plot(x, h_predict_1, '-', color='red', label = "Reconstructed solution")

plt.xlabel("x")
plt.ylabel("$|h(x)|$")
plt.title(f"Comparison of the reference and reconstructed Schrödinger solutions at t = {t1}")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig(f"Comparison_PINN_Ref_Schrodinger_t_{t1}_Run_{Run}.png")
plt.show()


# t = 0.79

t2 = 0.79
index2 = np.argmin(np.abs(t - t2)) 
h_exact_2 = h_norm_exacte[:,index2]
h_predict_2 = h_norm_pred[:,index2]

plt.plot(x, h_exact_2, '--', color = 'blue', label ="Reference solution")
plt.plot(x, h_predict_2, '-', color='red', label = "Reconstructed solution")

plt.xlabel("x")
plt.ylabel("$|h(x)|$")
plt.title(f"Comparison of the reference and reconstructed Schrödinger solutions at t = {t2}")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig(f"Comparison_PINN_Ref_Schrodinger_t_{t2}_Run_{Run}.png")
plt.show()

# t = 0.98

t3 = 0.98
index3 = np.argmin(np.abs(t - t3)) 
h_exact_3 = h_norm_exacte[:,index3]
h_predict_3 = h_norm_pred[:,index3]

plt.plot(x, h_exact_3, '--', color = 'blue', label ="Reference solution")
plt.plot(x, h_predict_3, '-', color='red', label = "Reconstructed solution")

plt.xlabel("x")
plt.ylabel("$|h(x)|$")
plt.title(f"Comparison of the reference and reconstructed Schrödinger solutions at t = {t3}")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig(f"Comparison_PINN_Ref_Schrodinger_t_{t3}_Run_{Run}.png")
plt.show()
