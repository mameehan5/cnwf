import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skfem
import skfem.visuals.matplotlib as femplot
import torch
from torch.utils.data import DataLoader

from shampoo import Shampoo
from utils import (
    SupervisedSolnsDataset,
    conducting_sphere_potential_analytic_soln,
    evaluate_basis_sparse,
    process_boundary_groups,
)
from networks import PairwiseFlux_transformer, W_NN_transformer
from nonlinear_solver import NonlinearSolver
from trainers import SupervisedTrainer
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
    return charge_locations, solution_all, rhs_all


def relative_l2(pred, target):
    return torch.linalg.vector_norm(pred - target) / torch.linalg.vector_norm(target)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def scheduled_dropout_rate(epoch, total_epochs, initial_dropout_rate):
    if total_epochs <= 0:
        return initial_dropout_rate
    progress = epoch / total_epochs
    if progress < 0.8:
        return initial_dropout_rate
    if progress < 0.9:
        ramp_progress = (progress - 0.8) / 0.1
        return initial_dropout_rate * (1.0 - ramp_progress)
    return 0.0


def compute_boundary_flux_balance(solver, psi_hat, W, charge_locations, source_terms):
    psi_hat_reshaped = psi_hat.reshape(
        psi_hat.shape[0],
        solver.num_fields,
        -1,
    ).transpose(2, 1)
    M1_psi = solver.compute_M1(W)
    if solver.G is not None:
        oriented_areas = solver.compute_oriented_areas(W)
    else:
        oriented_areas = torch.zeros(psi_hat.shape[0], device=solver.device)

    total_flux = solver.delta0 @ psi_hat_reshaped
    if solver.flux_model is not None:
        total_flux = total_flux + solver.flux_model(
            psi_hat_reshaped,
            charge_locations,
            oriented_areas,
        )

    weighted_flux = M1_psi @ total_flux
    div_flux = solver.delta0.T @ weighted_flux
    boundary_flux = div_flux[:, -1, 0]
    total_source = source_terms.sum(dim=1)
    residual = boundary_flux + total_source
    return {
        "boundary_flux": boundary_flux,
        "total_source": total_source,
        "residual": residual,
        "rmse": residual.square().mean().sqrt(),
        "max_abs": residual.abs().max(),
        "div_flux": div_flux,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--npou", type=int, default=3)
    parser.add_argument("--num-iters", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--flux-lr-factor", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--momentum", type=float, default=0.0)
    parser.add_argument("--shampoo-update-freq", type=int, default=1)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--hidden-width", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout-rate", type=float, default=0.1)
    parser.add_argument("--cache-clear-cadence", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-x", type=float, default=0.25)
    parser.add_argument("--eval-y", type=float, default=0.15)
    parser.add_argument("--output", type=str, default="conducting_sphere_cnwf_results.pt")
    parser.add_argument("--skip-final-sweep", action="store_true")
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
    M = mesh_dict["M"]
    K = mesh_dict["K"]
    G = mesh_dict["G"]

    phi_evaluated_sparse, grad_phi_evaluated_sparse = evaluate_basis_sparse(basis)

    boundary_group_ids = torch.zeros_like(boundary_mask, dtype=torch.int32)
    boundary_group_ids[boundary_mask] = 1
    boundary_groups = process_boundary_groups(boundary_group_ids)

    K_lu, K_pivots, boundary_mask_solve = build_solver_cache(
        K, boundary_mask, device=device, dtype=dtype
    )

    charge_locations, potential_values, source_terms = generate_training_batch(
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

    # Initialize the dataset with exact-zero boundary values so its cached
    # Dirichlet BC tensor matches the notebook. The training loop below
    # overwrites solns with the numerical FEM solves before every epoch.
    initial_solns = torch.zeros_like(potential_values).unsqueeze(-1)
    train_dataset = SupervisedSolnsDataset(
        initial_solns,
        charge_locations,
        boundary_groups=boundary_groups,
    ).to(device)
    train_loader = DataLoader(train_dataset, batch_size=args.n_train, shuffle=False)

    W_model = W_NN_transformer(
        args.npou,
        len(node_positions),
        train_dataset.parameters.shape[1],
        node_positions,
        boundary_mask=boundary_mask,
        boundary_groups=boundary_groups,
        num_blocks=args.num_blocks,
        hidden_layer_width=args.hidden_width,
        num_heads=args.num_heads,
        dropout_rate=args.dropout_rate,
        use_norms=True,
    ).to(device)

    flux_model = PairwiseFlux_transformer(
        W_model.actual_Npou,
        train_dataset.parameters.shape[1],
        problem_dim=2,
        use_oriented_areas=True,
        num_blocks=args.num_blocks,
        latent_dim=args.hidden_width,
        num_heads=args.num_heads,
        use_norms=True,
        activation=torch.nn.Tanh(),
    ).to(device)

    # This matches the notebook: start the learned flux at zero.
    flux_model.final_projection.weight.data.fill_(0.0)
    flux_model.final_projection.bias.data.fill_(0.0)

    W_model_params = count_parameters(W_model)
    flux_model_params = count_parameters(flux_model)
    total_params = W_model_params + flux_model_params
    print(f"W_model trainable parameters: {W_model_params}")
    print(f"flux_model trainable parameters: {flux_model_params}")
    print(f"CNWF total trainable parameters: {total_params}")

    optimizer = Shampoo(
        [
            {
                "params": W_model.parameters(),
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "momentum": args.momentum,
            },
            {
                "params": flux_model.parameters(),
                "lr": args.flux_lr_factor * args.lr,
                "weight_decay": args.weight_decay,
                "momentum": args.momentum,
            },
        ],
        update_freq=args.shampoo_update_freq,
    )

    solver = NonlinearSolver(
        M,
        K,
        W_model,
        G=G,
        flux_model=flux_model,
        num_iters=args.num_iters,
        tol=args.tol,
        phi_evaluated_sparse=phi_evaluated_sparse,
        grad_phi_evaluated_sparse=grad_phi_evaluated_sparse,
        device=device,
    )
    solver.source_terms = source_terms.unsqueeze(-1).to(device)

    trainer = SupervisedTrainer(
        solver,
        train_loader,
        optimizers=optimizer,
        cache_clear_cadence=args.cache_clear_cadence,
    )

    data_generation_times = []
    training_times = []
    dropout_rate_record = []
    last_charge_locations = charge_locations
    last_potential_values = potential_values
    last_source_terms = source_terms

    for epoch in range(args.epochs):
        data_start = time.time()
        charge_locations, potential_values, source_terms = generate_training_batch(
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
        train_dataset.parameters = charge_locations
        train_dataset.solns = potential_values.unsqueeze(-1).to(device)
        solver.source_terms = source_terms.unsqueeze(-1).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        data_time = time.time() - data_start

        dropout_rate = scheduled_dropout_rate(epoch, args.epochs, args.dropout_rate)
        W_model.update_dropout_rate(dropout_rate)
        dropout_rate_record.append(dropout_rate)

        train_start = time.time()
        trainer.train(1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.time() - train_start

        data_generation_times.append(data_time)
        training_times.append(train_time)
        last_charge_locations = charge_locations
        last_potential_values = potential_values
        last_source_terms = source_terms

        print(f"Data generation took {data_time:.6f} seconds")
        print(f"W_model dropout rate: {dropout_rate:.6f}")
        print(f"Training took {train_time:.6f} seconds")

    final_outputs = None
    final_rel_l2 = None
    if not args.skip_final_sweep:
        final_outputs = trainer.dataset_sweep(
            train_dataset,
            batch_size=args.n_train,
            run_in_eval_mode=False,
        )
        final_rel_l2 = relative_l2(
            final_outputs["nodal_solns"].squeeze(-1).to(device),
            last_potential_values,
        ).item()
        print(f"Final mesh relative L2: {final_rel_l2:.7e}")

    eval_charge_locations, eval_target, eval_source_terms = generate_training_batch(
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
    eval_dir_bcs = torch.zeros(
        1,
        W_model.actual_Npou - W_model.Npou,
        1,
        device=device,
        dtype=dtype,
    )
    solver.source_terms = eval_source_terms.unsqueeze(-1).to(device)
    with torch.no_grad():
        _, eval_mse, eval_prediction, eval_psi_hat, eval_W, eval_itrs, _, _ = (
            solver.solve_multifield(
                eval_charge_locations,
                eval_target.unsqueeze(-1),
                dir_bcs=eval_dir_bcs,
                neu_bcs=[],
            )
        )
    eval_prediction = eval_prediction.squeeze(-1)
    eval_rel_l2 = relative_l2(eval_prediction, eval_target).item()
    eval_flux_balance = compute_boundary_flux_balance(
        solver,
        eval_psi_hat,
        eval_W,
        eval_charge_locations,
        eval_source_terms,
    )
    p1_flux_operator = build_p1_boundary_flux_operator(
        mesh,
        device=device,
        dtype=dtype,
    )
    eval_p1_flux_balance = p1_flux_balance(eval_prediction, p1_flux_operator)
    print(f"Eval mesh relative L2: {eval_rel_l2:.7e}")
    print(
        "Eval boundary flux balance RMSE: "
        f"{eval_flux_balance['rmse'].item():.7e}"
    )
    print(f"Eval P1 boundary flux residual: {eval_p1_flux_balance['residual'].item():.7e}")

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_dir / output_path

    result = {
        "W_model_state_dict": W_model.state_dict(),
        "flux_model_state_dict": flux_model.state_dict(),
        "train_mse_loss_record": trainer.train_mse_loss_record,
        "train_avg_itrs_record": trainer.train_avg_itrs_record,
        "data_generation_times": data_generation_times,
        "training_times": training_times,
        "dropout_rate_record": dropout_rate_record,
        "last_charge_locations": last_charge_locations.detach().cpu(),
        "last_potential_values": last_potential_values.detach().cpu(),
        "last_source_terms": last_source_terms.detach().cpu(),
        "node_positions": node_positions.detach().cpu(),
        "boundary_mask": boundary_mask.detach().cpu(),
        "final_rel_l2": final_rel_l2,
        "eval_charge_location": eval_charge_locations.detach().cpu(),
        "eval_prediction": eval_prediction.detach().cpu(),
        "eval_target": eval_target.detach().cpu(),
        "eval_rel_l2": eval_rel_l2,
        "eval_mse": eval_mse.detach().cpu(),
        "eval_psi_hat": eval_psi_hat.detach().cpu(),
        "eval_W": eval_W.detach().cpu(),
        "eval_itrs": eval_itrs,
        "eval_flux_balance": {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in eval_flux_balance.items()
        },
        "eval_p1_flux_balance": {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in eval_p1_flux_balance.items()
        },
        "parameter_counts": {
            "W_model": W_model_params,
            "flux_model": flux_model_params,
            "total": total_params,
        },
        "args": vars(args),
    }
    if final_outputs is not None:
        result["final_outputs"] = {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in final_outputs.items()
        }

    torch.save(result, output_path)
    print(f"Saved results to {output_path}")

    if args.plot:
        plt.figure()
        plt.loglog(trainer.train_mse_loss_record, label="Training MSE")
        plt.legend()
        plt.xlabel("Epoch")

        if final_outputs is not None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5, 10))
            ndx = 0
            pred_np = final_outputs["nodal_solns"][ndx].squeeze().detach().cpu().numpy()
            target_np = last_potential_values[ndx].detach().cpu().numpy()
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
            ax1.set_title("CNWF")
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
