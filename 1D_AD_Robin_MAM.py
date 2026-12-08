# %% [markdown]
# # 1D Advection–Diffusion with a Robin Outflow (Learned Whitney-Form Coarse Spaces)
#
# H(grad) / Whitney-form ROM for 1D advection–diffusion with a **Robin** condition on the right
# endpoint. This mirrors `1D_advection_diffusion_MAM.py` but:
# * the right boundary ties the outgoing total flux to the boundary value via a Biot number `Bi`,
# * the parameters are `mu = (eps, Bi)`,
# * the solver is `RobinNonlinearSolver`, which keeps `x=1` as a natural (flux) row.

# %%
import os

import numpy as np
import torch
import skfem
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display
from torch.utils.data import DataLoader

import scikitfem_util
from networks import W_NN_transformer, PairwiseFlux_transformer
from robin_nonlinear_solver import RobinNonlinearSolver
from trainers import SupervisedTrainer
from utils import process_boundary_groups, SupervisedSolnsDataset, evaluate_basis_sparse
from soap import SOAP

IMG_DIR = "1D_AD_Robin_MAM_images"
os.makedirs(IMG_DIR, exist_ok=True)


def savefig(name):
    """Save the current figure into IMG_DIR and close it."""
    path = os.path.join(IMG_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("saved:", path)


torch.set_default_dtype(torch.float64)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")
torch.manual_seed(0)
np.random.seed(0)
print("device:", device)

# %% [markdown]
# ## Problem statement
#
# Find $u:[0,1]\to\mathbb{R}$ with total flux $F = u - \varepsilon u'$ and $F' = 0$. The left end is
# Dirichlet, the right end is Robin:
# $$
# u(0) = 1, \qquad F(1) = \mathrm{Bi}\,\big(u(1) - u_R\big), \quad u_R = 0.
# $$
# $\mathrm{Bi}\to\infty$ recovers the Dirichlet condition $u(1)=u_R$; $\mathrm{Bi}\to 0$ recovers a
# no-flux condition $F(1)=0$. The parameters are $\mu=(\varepsilon,\mathrm{Bi})$.
#
# ### Analytic solution
#
# Since $F\equiv A$ is constant, $-\varepsilon u' + u = A$ gives $u(x) = A + C e^{x/\varepsilon}$.
# With $u(0)=1$ and the Robin law ($u_R=0$),
# $$
# A = \frac{\mathrm{Bi}}{\mathrm{Bi} + (1-\mathrm{Bi})\,e^{-1/\varepsilon}}, \qquad C = 1 - A,
# $$
# and we evaluate stably as $u(x) = 1 + (1-A)\big(e^{x/\varepsilon}-1\big)$.

# %% [markdown]
# ## Ansatz and weak form
#
# Let $\{\lambda_a\}$ be the fine P1 hat functions. The coarse 0-forms are
# $\psi_i = \sum_a W_{ia}(\mu)\,\lambda_a$ with $\sum_i\psi_i\equiv 1$, and the Whitney 1-forms are
# $\psi_{ij} = \psi_i\nabla\psi_j - \psi_j\nabla\psi_i$. Expanding $u_H = \sum_i\hat u_i\psi_i$, the
# reduced residual is
# $$
# \mathcal{F}(\hat u) = W K W^\top \hat u + \delta_0^\top M_1\,\mathrm{NN}[\hat u;\theta,\mu].
# $$
# The **left** boundary POU row is overwritten with $\hat u_{\text{left}} - u_D$. The **right**
# (Robin) boundary POU row keeps its physical residual, which discretely represents the outgoing flux
# $F(1)$, and we add the rank-one Robin coupling
# $$
# \mathcal{F}_{\text{right}} + \mathrm{Bi}\,\big(\hat u_{\text{right}} - u_R\big) = 0,
# $$
# since $\hat u_{\text{right}} = u(1)$ (the boundary POU indicator traces to 1 at $x=1$).

# %%
n_fine = 513
mesh = skfem.MeshLine(np.linspace(0.0, 1.0, n_fine))
basis = skfem.Basis(mesh, skfem.ElementLineP1())

mesh_dict = scikitfem_util.construct_fine_scale_mesh_data(basis)
node_positions = mesh_dict["node_positions"]
boundary_mask = mesh_dict["node_is_boundary"].to(torch.bool)
M, K, G = mesh_dict["M"], mesh_dict["K"], mesh_dict["G"]
phi_evaluated_sparse, grad_phi_evaluated_sparse = evaluate_basis_sparse(basis)

num_nodes = node_positions.shape[0]
x = node_positions.squeeze(-1).cpu().numpy()
print("num_nodes:", num_nodes)

# Boundary groups: ONLY the Dirichlet end (x=0) is lifted. The Robin end (x=1)
# is a *natural* boundary with no appended POU, so it is NOT marked here --
# interior POUs extend to x=1 and u(1) is free. The Robin node is passed to the
# solver directly via robin_node_indices.
boundary_group_ids = torch.zeros(num_nodes, dtype=torch.int32)
boundary_group_ids[0] = 1
boundary_groups = process_boundary_groups(boundary_group_ids)

# Robin node = last fine-mesh node (x=1).
robin_node_indices = (-1,)

# IMPORTANT: the mask handed to W_model determines which fine nodes are
# *excluded* from the interior softmax partition. For a natural Robin end the
# Robin node must remain in the partition (so interior POUs have support there
# and u(1) is free). Therefore mask ONLY the Dirichlet node(s), NOT the full
# mesh boundary. Using mesh_dict["node_is_boundary"] here would zero every
# interior POU at x=1 and force u(1) = 0.
dirichlet_mask = torch.zeros(num_nodes, dtype=torch.bool)
dirichlet_mask[0] = True

left_value, reference_value = 1.0, 0.0


# %%
def flux_constant(eps, biot):
    """A = constant total flux F, with u_R = reference_value = 0."""
    return biot / (biot + (1.0 - biot) * np.exp(-1.0 / eps))


def analytic_solution(xv, eps, biot):
    """u(x) = 1 + (1 - A)(exp(x/eps) - 1), stable via expm1."""
    xv = np.asarray(xv)
    A = flux_constant(eps, biot)
    return left_value + (1.0 - A) * np.expm1(xv / eps)


# Parameter grid: mu = (eps, Bi). Bi sampled logarithmically, kept >= 1 so the
# solution stays O(1) (see the reference notebook's range discussion).
# training_epsilons = torch.linspace(0.05, 0.95, 11)
training_epsilons = torch.linspace(0.05, 0.95, 7)
# training_epsilons = torch.linspace(0.85, 0.95, 3)
training_log10_biots = torch.linspace(0.0, 1.0, 7)
# training_log10_biots = torch.linspace(0.1, 0.3, 3)
training_biots = 10.0**training_log10_biots

validation_epsilons = 0.5 * (training_epsilons[:-1] + training_epsilons[1:])
validation_log10_biots = 0.5 * (
    training_log10_biots[:-1] + training_log10_biots[1:]
)
validation_biots = 10.0**validation_log10_biots

print("training epsilons:  ", training_epsilons.tolist())
print("training Bi:        ", training_biots.tolist())


def parameter_grid(epsilons, biots):
    ee, bb = torch.meshgrid(epsilons, biots, indexing="ij")
    return torch.stack([ee.reshape(-1), bb.reshape(-1)], dim=1)


train_params = parameter_grid(training_epsilons, training_biots)
val_params = parameter_grid(validation_epsilons, validation_biots)
print("train_params shape:", tuple(train_params.shape))


def build_solns(params):
    rows = [
        torch.tensor(analytic_solution(x, float(e), float(b)))
        for e, b in params
    ]
    return torch.stack(rows)


train_solns = build_solns(train_params)
val_solns = build_solns(val_params)

train_dataset = SupervisedSolnsDataset(train_solns, train_params, boundary_groups)
val_dataset = SupervisedSolnsDataset(val_solns, val_params, boundary_groups)

train_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)

# %% [markdown]
# ### Training solutions
#
# One subplot per $\varepsilon$; within each, the Robin family is swept over $\mathrm{Bi}$.

# %%
def plot_family(params, solns, title, fname):
    eps_col = params[:, 0]
    biot_col = params[:, 1]
    unique_eps = torch.unique(eps_col)
    ncols = len(unique_eps)
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 3.5), squeeze=False)
    axes = axes[0]
    for ax, eps in zip(axes, unique_eps):
        rows = torch.nonzero(eps_col == eps, as_tuple=False).reshape(-1)
        for k in rows.tolist():
            ax.plot(x, solns[k].cpu().numpy(), label=f"Bi={biot_col[k].item():.2g}")
        ax.set(xlabel="x", ylabel="u(x)", xlim=(0, 1))
        ax.set_title(fr"$\epsilon={eps.item():.3g}$")
        ax.legend(fontsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    savefig(fname)


plot_family(train_params, train_solns, "Training solutions over (eps, Bi)", "01_training_solutions.png")

# %% [markdown]
# ## Coarse spaces and models
#
# Both networks now take `num_input_params = 2` for `mu = (eps, Bi)`. We append one boundary POU per
# group: group 1 (x=0) is Dirichlet, group 2 (x=1) is Robin.

# %%
num_interior_pous = 3
initial_dropout = 0.05

W_model = W_NN_transformer(
    num_interior_pous,
    num_nodes,
    2,  # num_input_params: (eps, Bi)
    node_positions,
    boundary_mask=dirichlet_mask,
    boundary_groups=boundary_groups,
    num_blocks=2,
    hidden_layer_width=128,
    num_heads=4,
    dropout_rate=initial_dropout,
    use_norms=True,
).to(device)

flux_model = PairwiseFlux_transformer(
    W_model.actual_Npou,
    2,  # num_input_params: (eps, Bi)
    num_fields=1,
    problem_dim=1,
    use_oriented_areas=True,
    num_blocks=2,
    latent_dim=128,
    num_heads=4,
    dropout_rate=0.0,
    use_norms=False,
    activation=torch.nn.Tanh(),
).to(device)

print("actual_Npou:", W_model.actual_Npou)

solver = RobinNonlinearSolver(
    M,
    K,
    W_model,
    num_fields=1,
    G=G,
    flux_model=flux_model,
    num_iters=30, # 30,
    tol=1e-8, # 1e-12,
    phi_evaluated_sparse=phi_evaluated_sparse,
    grad_phi_evaluated_sparse=grad_phi_evaluated_sparse,
    device=device,
    # Robin configuration: group 1 is Dirichlet (x=0); the Robin end (x=1) is
    # a natural boundary supplied by node index (no lifted boundary group).
    dirichlet_groups=(1,),
    robin_node_indices=robin_node_indices,
    robin_param_index=1,  # Bi is column 1 of the parameter row
    robin_reference_value=reference_value,
)
# solver.lm_damping = 0.0 # 1e-1 # 1e-2
# solver.loss_tol = 1e-6

# %% [markdown]
# ### Operator / mask inspection

# %%
with torch.no_grad():
    mu0 = torch.tensor([[0.5, 10.0]])
    W0 = solver.W_model(mu0)[0].to(device)
    print("W shape:", tuple(W0.shape))
    print("delta0 shape:", tuple(solver.delta0.shape))
    print("Dirichlet rows:    ", solver.dirichlet_keys.tolist())
    print("Robin node indices:", solver.robin_node_indices.tolist())
    print("POU traces at Robin node psi_i(1):",
          W0[:, solver.robin_node_indices].squeeze(-1).tolist())
    print("POU partition error (max |sum_i psi_i - 1|):",
          float((W0.sum(dim=0) - 1.0).abs().max()))

# %% [markdown]
# ## Training
#
# SOAP optimizer, per-epoch dropout annealing (no LR scheduler), as in the Dirichlet script.

# %%
optimizer = SOAP(
    list(W_model.parameters()) + list(flux_model.parameters()),
    lr=1e-3, # 3e-4, # 1e-3,
    weight_decay=0.0,
    precondition_frequency=1,
)

n_epochs = 1000 # 1500

trainer = SupervisedTrainer(
    solver,
    train_loader,
    val_loader=val_loader,
    val_cadence=10,
    optimizers=optimizer,
    checkpoint_dir="checkpoints_robin_mam_ad",
)

# %%

trainer.start_using_init_epoch = -1 # 500 # 100  # random initialization for the first 100 epochs; then start using the trainer's "median lookback" initialization


def print_health(epoch):
    """Log POU-collapse / Jacobian-health diagnostics on the training set."""
    with torch.no_grad():
        W = solver.W_model(train_params.to(device))
        # Jacobian at the converged forward solve, so we can report its
        # conditioning alongside the POU-collapse diagnostics. This is where
        # ballooning Newton iteration counts should show up (min_sigma_J -> 0
        # and/or cond_J blowing up).
        J, _, H_error, psi_hat = solver.jacobian_at_solution(
            train_params.to(device)
        )
    h = solver.health(W, J=J)
    # Reconstructed natural boundary value u(1) = sum_i u_hat_i psi_i(1),
    # distributed across all POUs (no orphan Robin DOF). Report its range.
    traces = W[:, :, solver.robin_node_indices]  # (batch, Npou, n_robin)
    coeffs = psi_hat.reshape(psi_hat.shape[0], solver.num_fields, -1)
    u_robin = torch.einsum("bfi,bir->bfr", coeffs, traces).reshape(
        psi_hat.shape[0], -1
    )
    print(
        f"[health] epoch {epoch:4d}  "
        f"min_pou_max_mass_frac={h['min_pou_max_mass_frac']:.3e}  "
        f"min_eff_active_pous={h['min_eff_active_pous']:.3f}  "
        f"max_pou_overlap={h['max_pou_overlap']:.3e}  "
        f"min_sigma_J={h['min_sigma_J']:.3e}  "
        f"cond_J={h['cond_J']:.3e}  "
        f"max_H_error={float(H_error.max()):.3e}  "
        f"u_robin[min,max]=[{float(u_robin.min()):.3e}, {float(u_robin.max()):.3e}]"
    )


health_every = 5
for epoch in range(n_epochs):
    trainer.train(1)
    if epoch % health_every == 0 or epoch == n_epochs - 1:
        print_health(epoch)
    if epoch == 300:
        W_model.update_dropout_rate(0.0)

W_model.update_dropout_rate(0.0)
solver.eval()

# %% [markdown]
# ### Robin boundary diagnostic
#
# Compare the reconstructed natural boundary value `u(1) = sum_i u_hat_i psi_i(1)`
# against the analytic `u(1)`. If the Robin law is satisfied, the discrete
# outgoing flux should match `F(1) = Bi (u(1) - u_R)`.

# %%
with torch.no_grad():
    u_robin_diag = solver.robin_boundary_value(train_params.to(device))
u_robin_diag = u_robin_diag.squeeze(-1).cpu().numpy()
print("\n[Robin boundary diagnostic]  columns: eps, Bi, u(1)_model, "
      "u(1)_true, Bi*(u(1)_model-u_R), F(1)_true")
for k, (e, b) in enumerate(train_params):
    e, b = float(e), float(b)
    u1_true = float(analytic_solution(1.0, e, b))
    F1_true = flux_constant(e, b)
    u1_model = float(u_robin_diag[k])
    robin_flux_model = b * (u1_model - reference_value)
    print(
        f"  eps={e:.3g}  Bi={b:.3g}  "
        f"u(1)_model={u1_model:+.4e}  u(1)_true={u1_true:+.4e}  "
        f"Bi*(u-u_R)={robin_flux_model:+.4e}  F(1)_true={F1_true:+.4e}"
    )

# %% [markdown]
# ### Loss history

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(trainer.train_mse_loss_record, label="train MSE")
val_rec = [v for v in trainer.val_mse_loss_record if v is not None]
if val_rec:
    ax.semilogy(
        np.linspace(0, len(trainer.train_mse_loss_record) - 1, len(val_rec)),
        val_rec,
        "o-",
        label="val MSE",
    )
ax.set_xlabel("epoch")
ax.set_ylabel("MSE")
ax.set_title("Loss history")
ax.legend()
plt.tight_layout()
savefig("02_loss_history.png")

# %% [markdown]
# ## Solution plots
#
# Reduced solutions vs. analytic, one subplot per $\varepsilon$, curves over $\mathrm{Bi}$.

# %%
train_sweep = trainer.train_dataset_sweep(batch_size=len(train_dataset))
val_sweep = trainer.val_dataset_sweep(batch_size=len(val_dataset))


def plot_fit(params, sweep, solns, title, fname):
    eps_col = params[:, 0]
    biot_col = params[:, 1]
    unique_eps = torch.unique(eps_col)
    nodal = sweep["nodal_solns"]
    ncols = len(unique_eps)
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 3.5), squeeze=False)
    axes = axes[0]
    for ax, eps in zip(axes, unique_eps):
        rows = torch.nonzero(eps_col == eps, as_tuple=False).reshape(-1)
        for k in rows.tolist():
            line, = ax.plot(
                x, nodal[k].squeeze().cpu().numpy(),
                label=f"Bi={biot_col[k].item():.2g}",
            )
            ax.plot(x, solns[k].cpu().numpy(), "--", lw=1.0, color=line.get_color())
        ax.set(xlabel="x", ylabel="u(x)", xlim=(0, 1))
        ax.set_title(fr"$\epsilon={eps.item():.3g}$")
        ax.legend(fontsize=6)
    fig.suptitle(title + " (dashed = analytic)")
    fig.tight_layout()
    savefig(fname)


plot_fit(train_params, train_sweep, train_solns, "Training fit", "03_training_fit.png")
plot_fit(val_params, val_sweep, val_solns, "Validation fit", "04_validation_fit.png")

# %% [markdown]
# ## Learned POUs over $\mathrm{Bi}$ at fixed $\varepsilon$
#
# Animation of the coarse 0-forms as $\mathrm{Bi}$ sweeps, with $\varepsilon$ held fixed.

# %%
eps_fixed = 0.5
biot_anim = 10.0 ** torch.linspace(0.0, 1.0, 40)
W_stack = []
with torch.no_grad():
    for b in biot_anim:
        mu = torch.tensor([[eps_fixed, float(b)]])
        W_stack.append(solver.W_model(mu)[0].cpu().numpy())

fig, ax = plt.subplots(figsize=(7, 4))
lines = [ax.plot(x, W_stack[0][i], label=f"ψ_{i}")[0] for i in range(W_stack[0].shape[0])]
ax.set_ylim(-0.1, 1.1)
ax.set_xlabel("x")
ax.set_ylabel("ψ_i")
ax.legend(ncol=3, fontsize=8)
title = ax.set_title("")


def update(f):
    for i, ln in enumerate(lines):
        ln.set_ydata(W_stack[f][i])
    title.set_text(fr"POUs, ε={eps_fixed:.3g}, Bi={float(biot_anim[f]):.2g}")
    return lines + [title]


anim = FuncAnimation(fig, update, frames=len(biot_anim), interval=100, blit=False)
anim_path = os.path.join(IMG_DIR, "05_pous_over_biot.gif")
anim.save(anim_path, writer="pillow", fps=10)
print("saved:", anim_path)
plt.close(fig)
try:
    display(HTML(anim.to_jshtml()))
except Exception:
    pass

# %% [markdown]
# ## Robin consistency and global conservation
#
# We check two things from the reconstructed fine solution $u_H$:
# * the **Robin law** at $x=1$: $F(1) \approx \mathrm{Bi}\,(u(1) - u_R)$, and
# * **global conservation**: $F(0) - F(1) \approx 0$ (constant flux),
#
# where $F = u - \varepsilon u'$ with one-sided differences for $u'$.

# %%
def boundary_fluxes(nodal, eps):
    u = nodal.squeeze().cpu().numpy()
    h = x[1] - x[0]
    up0 = (u[1] - u[0]) / h
    up1 = (u[-1] - u[-2]) / h
    F0 = u[0] - eps * up0
    F1 = u[-1] - eps * up1
    return F0, F1, u[-1]


robin_defects = []
conservation_defects = []
for k, (e, b) in enumerate(train_params):
    e, b = float(e), float(b)
    F0, F1, u1 = boundary_fluxes(train_sweep["nodal_solns"][k], e)
    robin_defects.append(F1 - b * (u1 - reference_value))
    conservation_defects.append(F0 - F1)

robin_defects = np.array(robin_defects)
conservation_defects = np.array(conservation_defects)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
biot_np = train_params[:, 1].cpu().numpy()
eps_np = train_params[:, 0].cpu().numpy()
for e in np.unique(eps_np):
    sel = eps_np == e
    order = np.argsort(biot_np[sel])
    axes[0].plot(biot_np[sel][order], np.abs(robin_defects[sel])[order], "o-",
                 label=fr"$\epsilon={e:.3g}$")
    axes[1].plot(biot_np[sel][order], np.abs(conservation_defects[sel])[order], "o-",
                 label=fr"$\epsilon={e:.3g}$")
axes[0].set(xscale="log", yscale="log", xlabel="Bi",
            ylabel="|F(1) - Bi(u(1)-u_R)|", title="Robin law defect")
axes[1].set(xscale="log", yscale="log", xlabel="Bi",
            ylabel="|F(0) - F(1)|", title="Conservation defect")
axes[0].legend(fontsize=6)
axes[1].legend(fontsize=6)
fig.tight_layout()
savefig("06_robin_and_conservation_defects.png")