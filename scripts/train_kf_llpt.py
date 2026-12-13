import argparse

import numpy as np
import torch
import wandb
from torch.utils.data import DataLoader

from nucleus.data.kolmogorov import KolmogorovWindows, load_trajectories, split_train_val_test
from train_kf import (
    NORMALIZATION_TRAJECTORIES, add_common_args, build_and_record_model, fit, init_wandb, load_checkpoint,
    load_prior, rollout_and_save, training_future,
)

# the dataset has a single Reynolds number, so the conditioning input is a constant
CONDITION = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="(N, T, H, W) vorticity .npy at a single Reynolds number")
    parser.add_argument("--val-trajectories", type=int, default=13)
    parser.add_argument("--test-trajectories", type=int, default=13)
    parser.add_argument("--ensemble-seeds", type=int, nargs="+",
                        help="with --rollout-only: roll out the test set once per seed into rollout_test_seed<N>.npz")
    add_common_args(parser)
    # the trajectories hold 320 frames, so rollouts can run much longer than on KF_dataset;
    # a 64^2 frame at patch 4 is only 256 tokens, so full attention is cheap and sees the whole periodic domain,
    # which also removes the need for 8 blocks of depth to reach it
    parser.set_defaults(rollout_frames=300, attention="full", blocks=4)
    # the BubbleML runs' stabilizers: context noise, and unrolling 1 -> 2 -> 4 -> 6 blocks of the model's own
    # predictions during training (the corrector skips the unrolling, as its BubbleML module does)
    parser.set_defaults(context_noise=True, ar_rollout_schedule=[1, 2, 4, 6],
                        ar_rollout_milestones=[8000, 12000, 15000, 20000])
    return parser.parse_args()


def load_normalized(args, trajectory_indices: list, stats: dict) -> np.ndarray:
    vorticity = load_trajectories(args.data, trajectory_indices, args.downsample, args.skip_frames)
    return (vorticity - stats["mean"]) / stats["std"]


def prepare_stats(args, splits: dict, prior_stats: dict | None) -> dict:
    # the corrector must normalize exactly like the prior it refines
    if prior_stats is not None:
        return {"mean": prior_stats["mean"], "std": prior_stats["std"]}
    sample = load_trajectories(args.data, splits["train"][:NORMALIZATION_TRAJECTORIES], args.downsample,
                               args.skip_frames)
    return {"mean": float(sample.mean()), "std": float(sample.std())}


def window_loader(args, vorticity: np.ndarray, shuffle: bool, future: int) -> DataLoader:
    windows = KolmogorovWindows(vorticity, CONDITION, args.history, future, args.frame_stride)
    return DataLoader(windows, args.batch_size, shuffle=shuffle, drop_last=shuffle, num_workers=args.num_workers,
                      pin_memory=True, persistent_workers=args.num_workers > 0)


def roll_out_ensemble(args, model, prior, indices: list, stats: dict, noise_std: float, device: torch.device):
    if not args.rollout_only:
        raise ValueError("--ensemble-seeds only applies with --rollout-only")
    ground_truth = load_normalized(args, indices, stats)
    for seed in args.ensemble_seeds:
        # rollout_and_save seeds the sampler from args.seed
        args.seed = seed
        rollout_and_save(args, model, prior, f"test_seed{seed}", ground_truth, CONDITION, indices, stats, noise_std,
                         device)



def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    num_trajectories = np.load(args.data, mmap_mode="r").shape[0]
    splits = split_train_val_test(num_trajectories, args.val_trajectories, args.test_trajectories)
    print({name: f"{indices[0]}-{indices[-1]}" for name, indices in splits.items()}, flush=True)
    init_wandb(args)
    prior, prior_stats = load_prior(args, device)

    if args.rollout_only:
        model, _, stats = load_checkpoint(str(args.output_dir / "best.pt"), device)
        noise_std = stats["noise_std"]
    else:
        stats = prepare_stats(args, splits, prior_stats)
        model = build_and_record_model(args, device)
        # val windows are shuffled too, so the fixed number of val batches samples every val trajectory
        train_loader = window_loader(args, load_normalized(args, splits["train"], stats), True, training_future(args))
        val_loader = window_loader(args, load_normalized(args, splits["val"], stats), True, args.future)
        noise_std = fit(args, model, prior, train_loader, val_loader, stats, device)
        model, _, _ = load_checkpoint(str(args.output_dir / "best.pt"), device)

    if args.ensemble_seeds:
        roll_out_ensemble(args, model, prior, splits["test"][:args.rollout_trajectories], stats, noise_std, device)
    else:
        for name in ("test", "val"):
            indices = splits[name][:args.rollout_trajectories]
            rollout_and_save(args, model, prior, name, load_normalized(args, indices, stats), CONDITION, indices,
                             stats, noise_std, device)
    wandb.finish()


if __name__ == "__main__":
    main()
