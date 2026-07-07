import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skfem
import skfem.visuals.matplotlib as femplot
import torch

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
    return K_overwritten, K_lu, K_pivots, boundary_mask_solve


def generate_solution_batch(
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

    # Keep the analytic-potential calculation from the notebook so this script
    # follows the same data path; the numerical solve overwrites these values.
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
    return charge_locations, solution_all, rhs_all


def build_pod_basis(snapshots, num_modes):
    centered_snapshots = snapshots
    _, singular_values, vh = torch.linalg.svd(centered_snapshots, full_matrices=False)
    rank = min(num_modes, vh.shape[0])
    pod_basis = vh[:rank].T.contiguous()
    return pod_basis, singular_values


def pod_galerkin_predict(K_reduced, pod_basis, rhs_all):
    rhs_reduced = rhs_all @ pod_basis
    coeffs = torch.linalg.solve(K_reduced, rhs_reduced.T).T
    return coeffs @ pod_basis.T


def relative_l2(pred, target):
    return torch.linalg.vector_norm(pred - target) / torch.linalg.vector_norm(target)


def per_sample_relative_l2(pred, target):
    return torch.linalg.vector_norm(pred - target, dim=1) / torch.linalg.vector_norm(target, dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pod", type=int, default=1024)
    parser.add_argument("--num-modes", type=int, default=64)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-x", type=float, default=0.25)
    parser.add_argument("--eval-y", type=float, default=0.15)
    parser.add_argument("--output", type=str, default="conducting_sphere_pod_galerkin_results.pt")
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

    K_overwritten, K_lu, K_pivots, boundary_mask_solve = build_solver_cache(
        K, boundary_mask, device=device, dtype=dtype
    )
    p1_flux_operator = build_p1_boundary_flux_operator(
        mesh,
        device=device,
        dtype=dtype,
    )

    pod_start = time.time()
    pod_charge_locations, pod_snapshots, pod_source_terms = generate_solution_batch(
        basis,
        node_positions,
        boundary_mask,
        K_lu,
        K_pivots,
        boundary_mask_solve,
        args.n_pod,
        device,
        dtype,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    snapshot_time = time.time() - pod_start

    svd_start = time.time()
    pod_basis, singular_values = build_pod_basis(pod_snapshots, args.num_modes)
    K_reduced = pod_basis.T @ K_overwritten @ pod_basis
    if device.type == "cuda":
        torch.cuda.synchronize()
    svd_time = time.time() - svd_start

    print(f"POD snapshot generation took {snapshot_time:.6f} seconds")
    print(f"POD SVD/projection took {svd_time:.6f} seconds")
    print(f"Kept {pod_basis.shape[1]} POD modes from {args.n_pod} snapshots")

    test_start = time.time()
    test_charge_locations, test_target, test_source_terms = generate_solution_batch(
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
    test_prediction = pod_galerkin_predict(K_reduced, pod_basis, test_source_terms)
    if device.type == "cuda":
        torch.cuda.synchronize()
    test_time = time.time() - test_start

    test_mse = torch.nn.functional.mse_loss(test_prediction, test_target).item()
    test_rel_l2 = relative_l2(test_prediction, test_target).item()
    test_rel_l2_per_sample = per_sample_relative_l2(test_prediction, test_target)
    test_p1_flux_balance = p1_flux_balance(test_prediction, p1_flux_operator)
    print(f"Test batch MSE: {test_mse:.7e}")
    print(f"Test batch relative L2: {test_rel_l2:.7e}")
    print(f"Test batch P1 boundary flux RMSE: {test_p1_flux_balance['rmse'].item():.7e}")
    print(f"Test batch evaluation took {test_time:.6f} seconds")

    eval_charge_locations, eval_target, eval_source_terms = generate_solution_batch(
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
    eval_prediction = pod_galerkin_predict(K_reduced, pod_basis, eval_source_terms)
    eval_rel_l2 = relative_l2(eval_prediction, eval_target).item()
    eval_p1_flux_balance = p1_flux_balance(eval_prediction, p1_flux_operator)
    print(f"Eval mesh relative L2: {eval_rel_l2:.7e}")
    print(f"Eval P1 boundary flux residual: {eval_p1_flux_balance['residual'].item():.7e}")

    total_energy = torch.sum(singular_values**2)
    captured_energy = torch.cumsum(singular_values**2, dim=0)
    if total_energy > 0:
        captured_energy = captured_energy / total_energy

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_dir / output_path

    torch.save(
        {
            "pod_basis": pod_basis.detach().cpu(),
            "singular_values": singular_values.detach().cpu(),
            "captured_energy": captured_energy.detach().cpu(),
            "K_reduced": K_reduced.detach().cpu(),
            "pod_charge_locations": pod_charge_locations.detach().cpu(),
            "pod_source_terms": pod_source_terms.detach().cpu(),
            "test_charge_locations": test_charge_locations.detach().cpu(),
            "test_target": test_target.detach().cpu(),
            "test_prediction": test_prediction.detach().cpu(),
            "test_source_terms": test_source_terms.detach().cpu(),
            "test_mse": test_mse,
            "test_rel_l2": test_rel_l2,
            "test_rel_l2_per_sample": test_rel_l2_per_sample.detach().cpu(),
            "test_p1_flux_balance": {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in test_p1_flux_balance.items()
            },
            "train_mse_loss_record": [test_mse],
            "train_rel_l2_record": [test_rel_l2],
            "node_positions": node_positions.detach().cpu(),
            "boundary_mask": boundary_mask.detach().cpu(),
            "eval_charge_location": eval_charge_locations.detach().cpu(),
            "eval_prediction": eval_prediction.detach().cpu(),
            "eval_target": eval_target.detach().cpu(),
            "eval_rel_l2": eval_rel_l2,
            "eval_p1_flux_balance": {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in eval_p1_flux_balance.items()
            },
            "parameter_counts": {"total": int(pod_basis.numel())},
            "timings": {
                "snapshot_generation": snapshot_time,
                "svd_projection": svd_time,
                "test_evaluation": test_time,
            },
            "args": vars(args),
        },
        output_path,
    )
    print(f"Saved results to {output_path}")

    if args.plot:
        plt.figure()
        plt.semilogy(
            np.arange(1, len(captured_energy.detach().cpu().numpy()) + 1),
            1.0 - captured_energy.detach().cpu().numpy(),
        )
        plt.xlabel("POD mode")
        plt.ylabel("Uncaptured snapshot energy")
        plt.tight_layout()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5, 10))
        ndx = 0
        pred_np = test_prediction[ndx].detach().cpu().numpy()
        target_np = test_target[ndx].detach().cpu().numpy()
        vmin = min(pred_np.min(), target_np.min())
        vmax = max(pred_np.max(), target_np.max())
        femplot.plot(basis, pred_np, ax=ax1, cmap="viridis", shading="gouraud", vmin=vmin, vmax=vmax)
        ax1.set_aspect("equal")
        ax1.set_title("POD-Galerkin")
        femplot.plot(basis, target_np, ax=ax2, cmap="viridis", shading="gouraud", vmin=vmin, vmax=vmax)
        ax2.set_aspect("equal")
        ax2.set_title("Numerical solve")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
