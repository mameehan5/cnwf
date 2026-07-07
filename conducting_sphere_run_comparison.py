import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import skfem
import skfem.visuals.matplotlib as femplot
import torch


MODELS = {
    "CNWF": {
        "script": "conducting_sphere_cnwf.py",
        "output": "conducting_sphere_cnwf_results.pt",
        "loss_key": "train_mse_loss_record",
    },
    "DeepONet": {
        "script": "conducting_sphere_deeponet.py",
        "output": "conducting_sphere_deeponet_results.pt",
        "loss_key": "train_mse_loss_record",
    },
    "FNO": {
        "script": "conducting_sphere_fno.py",
        "output": "conducting_sphere_fno_results.pt",
        "loss_key": "train_mse_loss_record",
    },
    "POD-Galerkin": {
        "script": "conducting_sphere_pod_galerkin.py",
        "output": "conducting_sphere_pod_galerkin_results.pt",
        "loss_key": "train_mse_loss_record",
    },
}


def load_result(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def run_models(args, repo_dir, output_dir):
    for model_name, spec in MODELS.items():
        output_path = output_dir / spec["output"]
        if args.skip_existing and output_path.exists():
            print(f"Skipping {model_name}; found {output_path}")
            continue

        command = [
            args.python,
            str(repo_dir / spec["script"]),
            "--n-train",
            str(args.n_train),
            "--eval-x",
            str(args.eval_x),
            "--eval-y",
            str(args.eval_y),
            "--seed",
            str(args.seed),
            "--output",
            str(output_path),
        ]
        if model_name == "POD-Galerkin":
            command.extend(
                [
                    "--n-pod",
                    str(args.n_pod),
                    "--num-modes",
                    str(args.num_modes),
                ]
            )
        else:
            command.extend(["--epochs", str(args.epochs)])
        if model_name == "CNWF" and args.cnwf_skip_final_sweep:
            command.append("--skip-final-sweep")

        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, cwd=repo_dir, check=True)


def plot_loss_history(results, output_dir):
    plt.figure(figsize=(6.5, 4.2))
    max_epochs = max(
        len(result[MODELS[model_name]["loss_key"]])
        for model_name, result in results.items()
    )
    for model_name, result in results.items():
        loss_key = MODELS[model_name]["loss_key"]
        losses = result[loss_key]
        if model_name == "POD-Galerkin" and len(losses) == 1 and max_epochs > 1:
            plt.axhline(losses[0], linestyle="--", label=model_name)
        else:
            epochs = range(1, len(losses) + 1)
            plt.semilogy(epochs, losses, label=model_name)
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    path = output_dir / "loss_history.png"
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved {path}")


def plot_eval_solutions(results, repo_dir, output_dir):
    mesh = skfem.MeshTri.load(str(repo_dir / "circle.msh"))
    basis = skfem.Basis(mesh, skfem.ElementTriP1())

    target = next(iter(results.values()))["eval_target"].squeeze().numpy()
    fields = [("Target", target)]
    for model_name, result in results.items():
        fields.append((model_name, result["eval_prediction"].squeeze().numpy()))

    vmin = min(field.min() for _, field in fields)
    vmax = max(field.max() for _, field in fields)

    fig, axes = plt.subplots(1, len(fields), figsize=(2.35 * len(fields), 2.85))
    if len(fields) == 1:
        axes = [axes]

    for ax, (title, field) in zip(axes, fields):
        femplot.plot(
            basis,
            field,
            ax=ax,
            cmap="viridis",
            shading="gouraud",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.tight_layout(pad=0.15)
    png_path = output_dir / "eval_solutions.png"
    eps_path = output_dir / "eval_solutions.eps"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(eps_path, format="eps", bbox_inches="tight", pad_inches=0.01)
    plt.close()
    print(f"Saved {png_path}")
    print(f"Saved {eps_path}")


def print_summary(results):
    for model_name, result in results.items():
        counts = result.get("parameter_counts", {})
        total_params = counts.get("total", "unknown")
        eval_rel_l2 = result.get("eval_rel_l2", None)
        final_loss = result[MODELS[model_name]["loss_key"]][-1]
        if eval_rel_l2 is None:
            print(f"{model_name}: params={total_params}, final_loss={final_loss:.7e}")
        else:
            print(
                f"{model_name}: params={total_params}, "
                f"final_loss={final_loss:.7e}, eval_rel_l2={eval_rel_l2:.7e}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10_000)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--eval-x", type=float, default=0.25)
    parser.add_argument("--eval-y", type=float, default=0.15)
    parser.add_argument("--n-pod", type=int, default=1024)
    parser.add_argument("--num-modes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="comparison_runs/conducting_sphere_1000")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--cnwf-skip-final-sweep", action="store_true")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        run_models(args, repo_dir, output_dir)

    results = {
        model_name: load_result(output_dir / spec["output"])
        for model_name, spec in MODELS.items()
    }
    print_summary(results)
    plot_loss_history(results, output_dir)
    plot_eval_solutions(results, repo_dir, output_dir)


if __name__ == "__main__":
    main()
