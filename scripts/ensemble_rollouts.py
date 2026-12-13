import argparse
import pathlib
import shutil

import h5py
import numpy as np

FIELDS = ("dfun", "temperature", "velx", "vely")


def load_prediction(case_dir: pathlib.Path) -> dict:
    with h5py.File(case_dir / "pred_trajectory.hdf5", "r") as handle:
        return {field: handle[field][:] for field in FIELDS}


def save_prediction(case_dir: pathlib.Path, prediction: dict):
    with h5py.File(case_dir / "pred_trajectory.hdf5", "w") as handle:
        for field, values in prediction.items():
            handle.create_dataset(field, data=values)


def ensemble_case(seed_dirs: list, case_name: str, output_dir: pathlib.Path) -> float:
    members = [load_prediction(seed_dir / case_name) for seed_dir in seed_dirs]
    mean_prediction = {field: np.mean([member[field] for member in members], axis=0) for field in FIELDS}
    case_output = output_dir / case_name
    case_output.mkdir(parents=True, exist_ok=True)
    save_prediction(case_output, mean_prediction)
    # ground truth and sim params are identical across seeds
    for name in ("gt_trajectory.hdf5", "sim_params.json"):
        shutil.copy(seed_dirs[0] / case_name / name, case_output / name)
    spread = np.mean([np.std([member[field] for member in members], axis=0).mean() for field in FIELDS])
    return float(spread)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=pathlib.Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--prefix", default="rollouts_fm_prior_seed")
    args = parser.parse_args()

    seed_dirs = [args.checkpoint_dir / f"{args.prefix}{seed}" for seed in args.seeds]
    output_dir = args.checkpoint_dir / f"{args.prefix.removesuffix('_seed')}_ensemble{len(args.seeds)}"
    case_names = sorted(path.name for path in seed_dirs[0].iterdir() if path.is_dir())
    for case_name in case_names:
        spread = ensemble_case(seed_dirs, case_name, output_dir)
        print(f"{case_name}: mean per-pixel spread across {len(seed_dirs)} seeds = {spread:.4f}")
    print(f"wrote {output_dir}")


if __name__ == "__main__":
    main()
