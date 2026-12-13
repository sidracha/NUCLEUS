import argparse
import json
import pathlib

import h5py
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nucleus.utils.physical_metrics import eikonal, liquid_temperature, vapor_volume_at_height  # noqa: E402

FIELDS = ("dfun", "temperature", "velx", "vely")
GROUND_TRUTH_COLOR = "#2b2b2b"
# categorical slots 1 and 2 of the dataviz reference palette, in fixed order
RUN_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
# divergence is only expected to vanish away from interfaces, as in physical_metrics.liquid_divergence
INTERFACE_MARGIN = -1.0


def load_trajectory(path: pathlib.Path, num_frames: int) -> dict:
    with h5py.File(path, "r") as handle:
        return {field: torch.from_numpy(handle[field][:num_frames]).squeeze(-1) for field in FIELDS}


def mean_abs_liquid_divergence(velx: torch.Tensor, vely: torch.Tensor, sdf: torch.Tensor,
                               grid_spacing: float) -> torch.Tensor:
    # the signed mean in physical_metrics.liquid_divergence lets positive and negative regions
    # cancel, so the magnitude is averaged over the masked liquid cells instead
    (velx_grad_x,) = torch.gradient(velx, spacing=grid_spacing, dim=-1)
    (vely_grad_y,) = torch.gradient(vely, spacing=grid_spacing, dim=-2)
    liquid = (sdf < INTERFACE_MARGIN).to(velx.dtype)
    return ((velx_grad_x + vely_grad_y).abs() * liquid).sum(dim=(-2, -1)) / liquid.sum(dim=(-2, -1)).clamp(min=1)


def trajectory_metrics(trajectory: dict, grid_spacing: float) -> dict:
    sdf = trajectory["dfun"]
    domain_width = sdf.shape[-1] * grid_spacing
    return {
        "vapor_profile": (vapor_volume_at_height(sdf, grid_spacing, grid_spacing) / domain_width).mean(dim=0),
        "liquid_temperature": liquid_temperature(trajectory["temperature"], sdf),
        "liquid_divergence": mean_abs_liquid_divergence(trajectory["velx"], trajectory["vely"], sdf, grid_spacing),
        "eikonal": eikonal(sdf, grid_spacing, grid_spacing),
    }


def plot_series(axis, metrics_by_label: dict, key: str, frames: np.ndarray):
    for label, (metrics, color) in metrics_by_label.items():
        axis.plot(frames, metrics[key].numpy(), color=color, linewidth=2 if color == GROUND_TRUTH_COLOR else 1.5,
                  label=label)


def style_axis(axis, title: str, xlabel: str, ylabel: str):
    axis.set_title(title, loc="left", fontsize=11)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(color="#e4e3dc", linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)


def plot_case(case_name: str, metrics_by_label: dict, heights: np.ndarray, start_frame: int, output_dir: pathlib.Path):
    num_frames = len(next(iter(metrics_by_label.values()))[0]["eikonal"])
    frames = np.arange(start_frame, start_frame + num_frames)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for label, (metrics, color) in metrics_by_label.items():
        axes[0, 0].plot(metrics["vapor_profile"].numpy(), heights, color=color,
                        linewidth=2 if color == GROUND_TRUTH_COLOR else 1.5, label=label)
    style_axis(axes[0, 0], "Vapor fraction by height (time-averaged)", "vapor fraction", "height")
    plot_series(axes[0, 1], metrics_by_label, "liquid_temperature", frames)
    style_axis(axes[0, 1], "Mean liquid temperature", "frame", "temperature")
    plot_series(axes[1, 0], metrics_by_label, "liquid_divergence", frames)
    style_axis(axes[1, 0], "Mean |divergence| in liquid (sdf < -1)", "frame", "|∇·u|")
    plot_series(axes[1, 1], metrics_by_label, "eikonal", frames)
    axes[1, 1].axhline(1.0, color="#8a8980", linewidth=0.8, linestyle="--")
    style_axis(axes[1, 1], "Eikonal  mean ‖∇φ‖  (ideal 1)", "frame", "‖∇φ‖")
    axes[0, 0].legend(frameon=False)
    figure.suptitle(case_name, fontsize=13)
    figure.savefig(output_dir / f"{case_name}.png", dpi=120)
    plt.close(figure)


def parse_runs(run_args: list) -> dict:
    return {label: pathlib.Path(path) for label, path in (run_arg.split("=", 1) for run_arg in run_args)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="label=rollouts_dir, repeatable")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--start-frame", type=int, default=300)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    runs = parse_runs(args.run)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    first_run = next(iter(runs.values()))
    case_names = sorted(path.name for path in first_run.iterdir() if (path / "gt_trajectory.hdf5").exists())
    for case_name in case_names:
        with open(first_run / case_name / "sim_params.json", "r") as handle:
            sim_params = json.load(handle)
        ground_truth = load_trajectory(first_run / case_name / "gt_trajectory.hdf5", args.frames)
        height, width = ground_truth["dfun"].shape[-2:]
        grid_spacing = (sim_params["x_max"] - sim_params["x_min"]) / width
        heights = sim_params["y_min"] + (np.arange(height) + 0.5) * grid_spacing
        metrics_by_label = {"ground truth": (trajectory_metrics(ground_truth, grid_spacing), GROUND_TRUTH_COLOR)}
        for (label, run_dir), color in zip(runs.items(), RUN_COLORS):
            prediction = load_trajectory(run_dir / case_name / "pred_trajectory.hdf5", args.frames)
            metrics_by_label[label] = (trajectory_metrics(prediction, grid_spacing), color)
        plot_case(case_name, metrics_by_label, heights, args.start_frame, args.output_dir)
        print(f"plotted {case_name}", flush=True)


if __name__ == "__main__":
    main()
