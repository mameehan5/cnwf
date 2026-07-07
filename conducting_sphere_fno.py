import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skfem
import skfem.visuals.matplotlib as femplot
import torch
from neuralop.models import FNO
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay

from shampoo import Shampoo
from utils import conducting_sphere_potential_analytic_soln
from conducting_sphere_flux_diagnostics import (
    build_p1_boundary_flux_operator,
    p1_flux_balance,
)

import scikitfem_util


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


def build_grid(grid_size, device, dtype):
    x_grid = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=dtype)
    y_grid = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=dtype)
    X, Y = torch.meshgrid(x_grid, y_grid, indexing="ij")
    disk_mask = (X.square() + Y.square()) <= 1.0
    coords = torch.stack((X, Y), dim=0)
    return x_grid, y_grid, X, Y, disk_mask, coords


def nearest_pixel_sources(charge_locations, x_grid, y_grid, grid_size, device, dtype):
    source = torch.zeros(
        len(charge_locations), 1, grid_size, grid_size, device=device, dtype=dtype
    )
    for batch_index, (x_charge, y_charge) in enumerate(charge_locations):
        ix = torch.argmin(torch.abs(x_grid - x_charge)).item()
        iy = torch.argmin(torch.abs(y_grid - y_charge)).item()
        source[batch_index, 0, ix, iy] = 1.0
    return source


def interpolate_mesh_to_grid(values, triangulation, grid_points, grid_size):
    values_np = values.detach().cpu().numpy()
    grid_values = []
    for sample_values in values_np:
        interpolator = LinearNDInterpolator(triangulation, sample_values, fill_value=0.0)
        grid_values.append(interpolator(grid_points).reshape(grid_size, grid_size))
    return np.stack(grid_values, axis=0)


def interpolate_grid_to_mesh(pred_grid, x_grid_np, y_grid_np, node_positions_np):
    pred_np = pred_grid.detach().cpu().numpy()
    pred_nodes = []
    for sample_grid in pred_np:
        interpolator = RegularGridInterpolator(
            (x_grid_np, y_grid_np),
            sample_grid,
            bounds_error=False,
            fill_value=0.0,
        )
        pred_nodes.append(interpolator(node_positions_np))
    return torch.as_tensor(np.stack(pred_nodes, axis=0), dtype=pred_grid.dtype)


def generate_training_batch(
    basis,
    node_positions,
    boundary_mask,
    K_lu,
    K_pivots,
    boundary_mask_solve,
    triangulation,
    grid_points,
    x_grid,
    y_grid,
    coords,
    disk_mask,
    n_examples,
    grid_size,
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

    mesh_solution = torch.linalg.lu_solve(K_lu, K_pivots, rhs_all.T).T
    target_grid_np = interpolate_mesh_to_grid(
        mesh_solution, triangulation, grid_points, grid_size
    )
    target_grid = torch.as_tensor(target_grid_np, device=device, dtype=dtype).unsqueeze(1)
    target_grid = target_grid * disk_mask.to(dtype).view(1, 1, grid_size, grid_size)

    source_grid = nearest_pixel_sources(
        charge_locations, x_grid, y_grid, grid_size, device, dtype
    )
    mask_channel = disk_mask.to(dtype).expand(len(charge_locations), 1, -1, -1)
    coord_channels = coords.expand(len(charge_locations), -1, -1, -1)
    input_grid = torch.cat((source_grid, mask_channel, coord_channels), dim=1)

    charge_locations = torch.as_tensor(charge_locations, device=device, dtype=dtype)
    return charge_locations, input_grid, target_grid, mesh_solution


def masked_mse(pred, target, disk_mask):
    mask = disk_mask.to(pred.dtype).view(1, 1, *disk_mask.shape)
    return ((pred - target).square() * mask).sum() / (mask.sum() * pred.shape[0])


def relative_l2(pred, target, mask=None):
    if mask is not None:
        mask = mask.to(pred.dtype).view(1, 1, *mask.shape)
        pred = pred * mask
        target = target * mask
    return torch.linalg.vector_norm(pred - target) / torch.linalg.vector_norm(target)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--n-modes", type=int, default=10)
    parser.add_argument("--hidden-channels", type=int, default=36)
    parser.add_argument("--n-layers", type=int, default=5)
    parser.add_argument("--lifting-channels", type=int, default=160)
    parser.add_argument("--projection-channels", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--momentum", type=float, default=0.0)
    parser.add_argument("--shampoo-update-freq", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-x", type=float, default=0.25)
    parser.add_argument("--eval-y", type=float, default=0.15)
    parser.add_argument("--output", type=str, default="conducting_sphere_fno_results.pt")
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

    K_lu, K_pivots, boundary_mask_solve = build_solver_cache(
        K, boundary_mask, device=device, dtype=dtype
    )

    x_grid, y_grid, X, Y, disk_mask, coords = build_grid(
        args.grid_size, device=device, dtype=dtype
    )
    grid_points = (
        torch.stack((X, Y), dim=-1).reshape(-1, 2).detach().cpu().numpy()
    )
    node_positions_np = node_positions.detach().cpu().numpy()
    triangulation = Delaunay(node_positions_np)
    x_grid_np = x_grid.detach().cpu().numpy()
    y_grid_np = y_grid.detach().cpu().numpy()

    model = FNO(
        n_modes=(args.n_modes, args.n_modes),
        in_channels=4,
        out_channels=1,
        hidden_channels=args.hidden_channels,
        n_layers=args.n_layers,
        lifting_channels=args.lifting_channels,
        projection_channels=args.projection_channels,
    ).to(device=device, dtype=dtype)

    total_params = count_parameters(model)
    print(f"FNO trainable parameters: {total_params}")

    optimizer = Shampoo(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        update_freq=args.shampoo_update_freq,
    )

    train_mse_loss_record = []
    train_grid_rel_l2_record = []
    train_mesh_rel_l2_record = []

    for epoch in range(args.epochs):
        data_start = time.time()
        charge_locations, input_grid, target_grid, mesh_solution = generate_training_batch(
            basis,
            node_positions,
            boundary_mask,
            K_lu,
            K_pivots,
            boundary_mask_solve,
            triangulation,
            grid_points,
            x_grid,
            y_grid,
            coords,
            disk_mask,
            args.n_train,
            args.grid_size,
            device,
            dtype,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        data_time = time.time() - data_start

        train_start = time.time()
        optimizer.zero_grad()
        pred_grid = model(input_grid)
        pred_grid = pred_grid * disk_mask.to(dtype).view(1, 1, args.grid_size, args.grid_size)
        loss = masked_mse(pred_grid, target_grid, disk_mask)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.time() - train_start

        grid_rel_l2 = relative_l2(pred_grid.detach(), target_grid, disk_mask).item()
        pred_mesh = interpolate_grid_to_mesh(
            pred_grid.detach().squeeze(1), x_grid_np, y_grid_np, node_positions_np
        ).to(device=device, dtype=dtype)
        mesh_rel_l2 = relative_l2(pred_mesh, mesh_solution).item()

        train_mse_loss_record.append(loss.item())
        train_grid_rel_l2_record.append(grid_rel_l2)
        train_mesh_rel_l2_record.append(mesh_rel_l2)

        print(
            f"Epoch {epoch + 1}: Train MSE Loss: {loss.item():.7e}, "
            f"Grid Rel L2: {grid_rel_l2:.7e}, Mesh Rel L2: {mesh_rel_l2:.7e}"
        )
        print(f"Data generation took {data_time:.6f} seconds")
        print(f"Training took {train_time:.6f} seconds")

    eval_charge_locations, eval_input_grid, eval_target_grid, eval_target_mesh = (
        generate_training_batch(
            basis,
            node_positions,
            boundary_mask,
            K_lu,
            K_pivots,
            boundary_mask_solve,
            triangulation,
            grid_points,
            x_grid,
            y_grid,
            coords,
            disk_mask,
            1,
            args.grid_size,
            device,
            dtype,
            charge_locations=[[args.eval_x, args.eval_y]],
        )
    )
    with torch.no_grad():
        eval_pred_grid = model(eval_input_grid)
        eval_pred_grid = eval_pred_grid * disk_mask.to(dtype).view(
            1, 1, args.grid_size, args.grid_size
        )
    eval_pred_mesh = interpolate_grid_to_mesh(
        eval_pred_grid.detach().squeeze(1), x_grid_np, y_grid_np, node_positions_np
    ).to(device=device, dtype=dtype)
    eval_pred_mesh[:, boundary_mask.to(device)] = 0.0
    eval_grid_rel_l2 = relative_l2(eval_pred_grid, eval_target_grid, disk_mask).item()
    eval_mesh_rel_l2 = relative_l2(eval_pred_mesh, eval_target_mesh).item()
    p1_flux_operator = build_p1_boundary_flux_operator(
        mesh,
        device=device,
        dtype=dtype,
    )
    eval_p1_flux_balance = p1_flux_balance(eval_pred_mesh, p1_flux_operator)
    print(f"Eval grid relative L2: {eval_grid_rel_l2:.7e}")
    print(f"Eval mesh relative L2: {eval_mesh_rel_l2:.7e}")
    print(f"Eval P1 boundary flux residual: {eval_p1_flux_balance['residual'].item():.7e}")

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_dir / output_path
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "train_mse_loss_record": train_mse_loss_record,
            "train_grid_rel_l2_record": train_grid_rel_l2_record,
            "train_mesh_rel_l2_record": train_mesh_rel_l2_record,
            "last_charge_locations": charge_locations.detach().cpu(),
            "last_input_grid": input_grid.detach().cpu(),
            "last_target_grid": target_grid.detach().cpu(),
            "last_pred_grid": pred_grid.detach().cpu(),
            "last_mesh_solution": mesh_solution.detach().cpu(),
            "last_pred_mesh": pred_mesh.detach().cpu(),
            "node_positions": node_positions.detach().cpu(),
            "boundary_mask": boundary_mask.detach().cpu(),
            "x_grid": x_grid.detach().cpu(),
            "y_grid": y_grid.detach().cpu(),
            "disk_mask": disk_mask.detach().cpu(),
            "eval_charge_location": eval_charge_locations.detach().cpu(),
            "eval_input_grid": eval_input_grid.detach().cpu(),
            "eval_target_grid": eval_target_grid.detach().cpu(),
            "eval_pred_grid": eval_pred_grid.detach().cpu(),
            "eval_target": eval_target_mesh.detach().cpu(),
            "eval_prediction": eval_pred_mesh.detach().cpu(),
            "eval_grid_rel_l2": eval_grid_rel_l2,
            "eval_rel_l2": eval_mesh_rel_l2,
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
        plt.loglog(train_mse_loss_record, label="Training grid MSE")
        plt.loglog(train_grid_rel_l2_record, label="Training grid relative L2")
        plt.loglog(train_mesh_rel_l2_record, label="Training mesh relative L2")
        plt.legend()
        plt.xlabel("Epoch")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5, 10))
        ndx = 0
        pred_np = pred_mesh[ndx].detach().cpu().numpy()
        target_np = mesh_solution[ndx].detach().cpu().numpy()
        vmin = min(pred_np.min(), target_np.min())
        vmax = max(pred_np.max(), target_np.max())
        femplot.plot(
            basis,
            pred_np,
            ax=ax1,
            cmap="viridis",
            shading="gouraud",
            vmin=vmin,
            vmax=vmax,
        )
        ax1.set_aspect("equal")
        ax1.set_title("FNO -> mesh")
        femplot.plot(
            basis,
            target_np,
            ax=ax2,
            cmap="viridis",
            shading="gouraud",
            vmin=vmin,
            vmax=vmax,
        )
        ax2.set_aspect("equal")
        ax2.set_title("Numerical solve")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
