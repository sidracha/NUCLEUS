import argparse
import json
import pathlib

import h5py
import numpy as np
import torch

from nucleus.plot.plotting import plot_case

FIELDS = ("dfun", "temperature", "velx", "vely")


def load_trajectory(path: pathlib.Path) -> torch.Tensor:
    with h5py.File(path, "r") as handle:
        # each field is saved as (T, H, W, 1), matching save_trajectory_as_hdf5
        return torch.from_numpy(np.concatenate([handle[field][:] for field in FIELDS], axis=-1))


def plot_rollout_dir(rollout_dir: pathlib.Path, plot_every: int, max_cases: int | None):
    case_dirs = sorted(path for path in rollout_dir.iterdir() if (path / "pred_trajectory.hdf5").exists())[:max_cases]
    for case_dir in case_dirs:
        prediction = load_trajectory(case_dir / "pred_trajectory.hdf5")
        target = load_trajectory(case_dir / "gt_trajectory.hdf5")
        with open(case_dir / "sim_params.json", "r") as handle:
            sim_params_dict = json.load(handle)
        plot_case(case_dir, sim_params_dict, prediction, target, plot_every)
        print(f"plotted {case_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout_dirs", type=pathlib.Path, nargs="+")
    parser.add_argument("--plot-every", type=int, default=10)
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args()
    for rollout_dir in args.rollout_dirs:
        plot_rollout_dir(rollout_dir, args.plot_every, args.max_cases)


if __name__ == "__main__":
    main()
