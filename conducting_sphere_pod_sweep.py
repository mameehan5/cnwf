import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import skfem
import torch

from conducting_sphere_pod_galerkin import (
    build_pod_basis,
    build_solver_cache,
    generate_solution_batch,
    per_sample_relative_l2,
    pod_galerkin_predict,
    relative_l2,
)

import scikitfem_util


def parse_int_list(value):
    return sorted({int(item.strip()) for item in value.split(",") if item.strip()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pod-values", type=str, default="64,128,256,512,1024")
    parser.add_argument("--num-modes-values", type=str, default="4,8,16,32,64,128,256,512,1024")
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="comparison_runs/pod_galerkin_sweep")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_pod_values = parse_int_list(args.n_pod_values)
    num_modes_values = parse_int_list(args.num_modes_values)
    if not n_pod_values:
        raise ValueError("Expected at least one --n-pod-values entry.")
    if not num_modes_values:
        raise ValueError("Expected at least one --num-modes-values entry.")

    repo_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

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
    if device.type == "cuda":
        torch.cuda.synchronize()
    test_generation_time = time.time() - test_start
    print(f"Generated fixed test batch of {args.n_train} charges in {test_generation_time:.6f} seconds")

    max_n_pod = max(n_pod_values)
    snapshot_start = time.time()
    pod_charge_locations, max_pod_snapshots, max_pod_source_terms = generate_solution_batch(
        basis,
        node_positions,
        boundary_mask,
        K_lu,
        K_pivots,
        boundary_mask_solve,
        max_n_pod,
        device,
        dtype,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    snapshot_generation_time = time.time() - snapshot_start
    print(f"Generated {max_n_pod} nested POD snapshots in {snapshot_generation_time:.6f} seconds")

    rows = []
    all_results = {}

    for n_pod in n_pod_values:
        pod_snapshots = max_pod_snapshots[:n_pod]
        max_valid_modes = min(max(num_modes_values), pod_snapshots.shape[0], pod_snapshots.shape[1])

        svd_start = time.time()
        pod_basis_full, singular_values = build_pod_basis(pod_snapshots, max_valid_modes)
        K_reduced_full = pod_basis_full.T @ K_overwritten @ pod_basis_full
        if device.type == "cuda":
            torch.cuda.synchronize()
        svd_time = time.time() - svd_start

        total_energy = torch.sum(singular_values**2)
        captured_energy = torch.cumsum(singular_values**2, dim=0)
        if total_energy > 0:
            captured_energy = captured_energy / total_energy

        all_results[n_pod] = {
            "singular_values": singular_values.detach().cpu(),
            "captured_energy": captured_energy.detach().cpu(),
            "svd_time": svd_time,
            "mode_results": {},
        }

        for num_modes in num_modes_values:
            if num_modes > pod_basis_full.shape[1]:
                continue

            eval_start = time.time()
            pod_basis = pod_basis_full[:, :num_modes]
            K_reduced = K_reduced_full[:num_modes, :num_modes]
            test_prediction = pod_galerkin_predict(
                K_reduced,
                pod_basis,
                test_source_terms,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_time = time.time() - eval_start

            test_mse = torch.nn.functional.mse_loss(test_prediction, test_target).item()
            test_rel_l2 = relative_l2(test_prediction, test_target).item()
            per_sample_rel_l2 = per_sample_relative_l2(test_prediction, test_target)
            mean_rel_l2 = per_sample_rel_l2.mean().item()
            median_rel_l2 = per_sample_rel_l2.median().item()

            row = {
                "n_pod": n_pod,
                "num_modes": num_modes,
                "test_mse": test_mse,
                "test_rel_l2": test_rel_l2,
                "mean_sample_rel_l2": mean_rel_l2,
                "median_sample_rel_l2": median_rel_l2,
                "eval_time": eval_time,
                "svd_time": svd_time,
            }
            rows.append(row)
            all_results[n_pod]["mode_results"][num_modes] = row

            print(
                f"n_pod={n_pod:5d}, modes={num_modes:4d}: "
                f"rel_l2={test_rel_l2:.7e}, mse={test_mse:.7e}"
            )

    csv_path = output_dir / "pod_galerkin_sweep.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "n_pod",
                "num_modes",
                "test_mse",
                "test_rel_l2",
                "mean_sample_rel_l2",
                "median_sample_rel_l2",
                "eval_time",
                "svd_time",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_path}")

    pt_path = output_dir / "pod_galerkin_sweep.pt"
    torch.save(
        {
            "rows": rows,
            "results": all_results,
            "n_pod_values": n_pod_values,
            "num_modes_values": num_modes_values,
            "test_charge_locations": test_charge_locations.detach().cpu(),
            "test_target": test_target.detach().cpu(),
            "test_source_terms": test_source_terms.detach().cpu(),
            "pod_charge_locations": pod_charge_locations.detach().cpu(),
            "max_pod_source_terms": max_pod_source_terms.detach().cpu(),
            "node_positions": node_positions.detach().cpu(),
            "boundary_mask": boundary_mask.detach().cpu(),
            "timings": {
                "test_generation": test_generation_time,
                "snapshot_generation": snapshot_generation_time,
            },
            "args": vars(args),
        },
        pt_path,
    )
    print(f"Saved {pt_path}")

    fig, ax = plt.subplots(1, 1, figsize=(4.8, 3.4))
    for n_pod in n_pod_values:
        mode_rows = [row for row in rows if row["n_pod"] == n_pod]
        mode_rows = sorted(mode_rows, key=lambda row: row["num_modes"])
        if not mode_rows:
            continue
        modes = [row["num_modes"] for row in mode_rows]
        mse_values = [row["test_mse"] for row in mode_rows]
        ax.loglog(modes, mse_values, marker="o", linewidth=1.5, label=f"$N_{{POD}}={n_pod}$")

    ax.set_xlabel("POD modes")
    ax.set_ylabel("Test batch MSE")
    ax.grid(True, which="both", color="0.85", linewidth=0.5)
    legend = ax.legend(fontsize=8, frameon=True)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("0.75")
    legend.get_frame().set_alpha(1.0)

    fig.tight_layout(pad=0.2)
    png_path = output_dir / "pod_galerkin_sweep.png"
    eps_path = output_dir / "pod_galerkin_sweep.eps"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(eps_path, format="eps", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {eps_path}")


if __name__ == "__main__":
    main()
