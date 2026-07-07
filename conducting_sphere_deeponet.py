import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skfem
import skfem.visuals.matplotlib as femplot
import torch

from shampoo import Shampoo
from utils import conducting_sphere_potential_analytic_soln
from conducting_sphere_flux_diagnostics import (
    build_p1_boundary_flux_operator,
    p1_flux_balance,
)

import scikitfem_util


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, width=128, depth=4, activation=torch.nn.GELU):
        super().__init__()
        layers = []
        last_dim = in_dim
        for _ in range(depth):
            layers.append(torch.nn.Linear(last_dim, width))
            layers.append(activation())
            last_dim = width
        layers.append(torch.nn.Linear(last_dim, out_dim))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepONet(torch.nn.Module):
    def __init__(
        self,
        branch_in_dim=2,
        trunk_in_dim=2,
        latent_dim=128,
        width=128,
        depth=4,
        boundary_mask=None,
    ):
        super().__init__()
        self.branch = MLP(branch_in_dim, latent_dim, width=width, depth=depth)
        self.trunk = MLP(trunk_in_dim, latent_dim, width=width, depth=depth)
        self.bias = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer(
            "interior_mask",
            None if boundary_mask is None else (~boundary_mask.to(torch.bool)).to(torch.get_default_dtype()),
        )

    def forward(self, charge_locations, node_positions):
        branch_features = self.branch(charge_locations)
        trunk_features = self.trunk(node_positions)
        output = branch_features @ trunk_features.T / np.sqrt(branch_features.shape[-1])
        output = output + self.bias
        if self.interior_mask is not None:
            output = output * self.interior_mask.unsqueeze(0)
        return output


def sample_charge_locations(n_examples):
    charge_locations = []
    while len(charge_locations) < n_examples:
        x_charge = np.random.rand() * 2 - 1
        y_charge = np.random.rand() * 2 - 1
        if np.sqrt(x_charge**2 + y_charge**2) > 0.9:
            continue
        charge_locations.append([x_charge, y_charge])
    return charge_locations


def build_solver_cache(K, boundary_mask, device, dtype):
    K_overwritten = K.to_dense().to(device=device, dtype=dtype).clone()
    boundary_mask_solve = boundary_mask.to(device=device, dtype=torch.bool)
    eye = torch.eye(K_overwritten.shape[0], device=device, dtype=dtype)
    K_overwritten[boundary_mask_solve] = eye[boundary_mask_solve]
    K_lu, K_pivots = torch.linalg.lu_factor(K_overwritten)
    return K_lu, K_pivots, boundary_mask_solve


def generate_training_batch(
    basis,
    node_positions,
    boundary_mask,
    K_lu,
    K_pivots,
    boundary_mask_solve,
    n_examples,
    device,
    dtype,
    charge_locations=None,
):
    if charge_locations is None:
        charge_locations = sample_charge_locations(n_examples)

    # Keep the analytic-potential calculation from the notebook so data generation
    # follows the same path; the numerical solve below overwrites these values.
    potential_values = []
    for x_charge, y_charge in charge_locations:
        potential = conducting_sphere_potential_analytic_soln(
            x_charge,
            y_charge,
            node_positions[:, 0],
            node_positions[:, 1],
        )
        potential[boundary_mask] = 0.0
        potential_values.append(potential)

    rhs_np = np.stack(
        [basis.point_source(np.array(loc)) for loc in charge_locations],
        axis=0,
    )
    rhs_all = torch.as_tensor(rhs_np, device=device, dtype=dtype)
    rhs_all[:, boundary_mask_solve] = 0.0

    solution_all = torch.linalg.lu_solve(K_lu, K_pivots, rhs_all.T).T
    charge_locations = torch.as_tensor(charge_locations, device=device, dtype=dtype)
    return charge_locations, solution_all


def relative_l2(pred, target):
    return torch.linalg.vector_norm(pred - target) / torch.linalg.vector_norm(target)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_circle_flux(model, charge_locations, n_quad=2048):
    device = charge_locations.device
    dtype = charge_locations.dtype
    theta = (
        torch.arange(n_quad, device=device, dtype=dtype)
        * (2.0 * torch.pi / n_quad)
    )
    boundary_points = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    boundary_points.requires_grad_(True)
    normal = boundary_points

    branch_features = model.branch(charge_locations)
    trunk_features = model.trunk(boundary_points)
    u_boundary = branch_features @ trunk_features.T / np.sqrt(branch_features.shape[-1])
    u_boundary = u_boundary + model.bias

    outward_flux = []
    for sample_index in range(charge_locations.shape[0]):
        grad_u = torch.autograd.grad(
            u_boundary[sample_index].sum(),
            boundary_points,
            retain_graph=sample_index + 1 < charge_locations.shape[0],
            create_graph=False,
        )[0]
        normal_derivative = (grad_u * normal).sum(dim=-1)
        outward_flux.append(-(2.0 * torch.pi / n_quad) * normal_derivative.sum())

    outward_flux = torch.stack(outward_flux)
    residual = outward_flux - 1.0
    return {
        "outward_flux": outward_flux,
        "residual": residual,
        "rmse": residual.square().mean().sqrt(),
        "mean_abs": residual.abs().mean(),
        "max_abs": residual.abs().max(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--momentum", type=float, default=0.0)
    parser.add_argument("--shampoo-update-freq", type=int, default=1)
    parser.add_argument("--width", type=int, default=288)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--latent-dim", type=int, default=224)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-x", type=float, default=0.25)
    parser.add_argument("--eval-y", type=float, default=0.15)
    parser.add_argument("--output", type=str, default="conducting_sphere_deeponet_results.pt")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    repo_dir = Path(__file__).resolve().parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.get_default_dtype()

    mesh = skfem.MeshTri.load(str(repo_dir / "circle.msh"))
    basis = skfem.Basis(mesh, skfem.ElementTriP1())

    mesh_dict = scikitfem_util.construct_fine_scale_mesh_data(basis)
    node_positions = mesh_dict["node_positions"]
    boundary_mask = mesh_dict["node_is_boundary"].to(torch.bool)
    K = mesh_dict["K"]

    node_positions_device = node_positions.to(device=device, dtype=dtype)
    K_lu, K_pivots, boundary_mask_solve = build_solver_cache(
        K, boundary_mask, device=device, dtype=dtype
    )

    model = DeepONet(
        latent_dim=args.latent_dim,
        width=args.width,
        depth=args.depth,
        boundary_mask=boundary_mask,
    ).to(device)

    total_params = count_parameters(model)
    print(f"DeepONet trainable parameters: {total_params}")

    optimizer = Shampoo(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        update_freq=args.shampoo_update_freq,
    )

    train_mse_loss_record = []
    train_rel_l2_record = []

    for epoch in range(args.epochs):
        data_start = time.time()
        charge_locations, potential_values = generate_training_batch(
            basis,
            node_positions,
            boundary_mask,
            K_lu,
            K_pivots,
            boundary_mask_solve,
            args.n_train,
            device,
            dtype,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        data_time = time.time() - data_start

        train_start = time.time()
        optimizer.zero_grad()
        pred = model(charge_locations, node_positions_device)
        loss = torch.nn.functional.mse_loss(pred, potential_values)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.time() - train_start

        rel_l2 = relative_l2(pred.detach(), potential_values).item()
        train_mse_loss_record.append(loss.item())
        train_rel_l2_record.append(rel_l2)

        print(
            f"Epoch {epoch + 1}: Train MSE Loss: {loss.item():.7e}, "
            f"Train Rel L2: {rel_l2:.7e}"
        )
        print(f"Data generation took {data_time:.6f} seconds")
        print(f"Training took {train_time:.6f} seconds")

    eval_charge_locations, eval_target = generate_training_batch(
        basis,
        node_positions,
        boundary_mask,
        K_lu,
        K_pivots,
        boundary_mask_solve,
        1,
        device,
        dtype,
        charge_locations=[[args.eval_x, args.eval_y]],
    )
    with torch.no_grad():
        eval_prediction = model(eval_charge_locations, node_positions_device)
    eval_rel_l2 = relative_l2(eval_prediction, eval_target).item()
    eval_circle_flux = estimate_circle_flux(model, eval_charge_locations)
    p1_flux_operator = build_p1_boundary_flux_operator(
        mesh,
        device=device,
        dtype=dtype,
    )
    eval_p1_flux_balance = p1_flux_balance(eval_prediction, p1_flux_operator)
    print(f"Eval mesh relative L2: {eval_rel_l2:.7e}")
    print(f"Eval circle flux residual: {eval_circle_flux['residual'].item():.7e}")
    print(f"Eval P1 boundary flux residual: {eval_p1_flux_balance['residual'].item():.7e}")

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_dir / output_path
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "train_mse_loss_record": train_mse_loss_record,
            "train_rel_l2_record": train_rel_l2_record,
            "last_charge_locations": charge_locations.detach().cpu(),
            "last_potential_values": potential_values.detach().cpu(),
            "last_predictions": pred.detach().cpu(),
            "node_positions": node_positions.detach().cpu(),
            "boundary_mask": boundary_mask.detach().cpu(),
            "eval_charge_location": eval_charge_locations.detach().cpu(),
            "eval_prediction": eval_prediction.detach().cpu(),
            "eval_target": eval_target.detach().cpu(),
            "eval_rel_l2": eval_rel_l2,
            "eval_circle_flux": {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in eval_circle_flux.items()
            },
            "eval_p1_flux_balance": {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in eval_p1_flux_balance.items()
            },
            "parameter_counts": {"total": total_params},
            "args": vars(args),
        },
        output_path,
    )
    print(f"Saved results to {output_path}")

    if args.plot:
        plt.figure()
        plt.loglog(train_mse_loss_record, label="Training MSE")
        plt.loglog(train_rel_l2_record, label="Training relative L2")
        plt.legend()
        plt.xlabel("Epoch")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5, 10))
        ndx = 0
        pred_np = pred[ndx].detach().cpu().numpy()
        target_np = potential_values[ndx].detach().cpu().numpy()
        vmin = min(pred_np.min(), target_np.min())
        vmax = max(pred_np.max(), target_np.max())
        femplot.plot(basis, pred_np, ax=ax1, cmap="viridis", shading="gouraud", vmin=vmin, vmax=vmax)
        ax1.set_aspect("equal")
        ax1.set_title("DeepONet")
        femplot.plot(basis, target_np, ax=ax2, cmap="viridis", shading="gouraud", vmin=vmin, vmax=vmax)
        ax2.set_aspect("equal")
        ax2.set_title("Numerical solve")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
