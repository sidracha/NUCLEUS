import pathlib

import numpy as np
import torch
from torch.utils.data import Dataset


def block_average(frames: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return frames
    *leading, height, width = frames.shape
    blocks = frames.reshape(*leading, height // factor, factor, width // factor, factor)
    return blocks.mean(axis=(-3, -1))


def load_trajectories(path: str, trajectory_indices: list, downsample: int, skip_frames: int) -> np.ndarray:
    data = np.load(path, mmap_mode="r")
    # one trajectory at a time, so float64 and full-resolution files never sit in memory whole
    return np.stack([
        block_average(np.asarray(data[index, skip_frames:], dtype=np.float32), downsample)
        for index in trajectory_indices
    ])


def reynolds_file(data_dir: str, reynolds: int) -> str:
    matches = sorted(pathlib.Path(data_dir).glob(f"KFvorticity_Re{reynolds}_*.npy"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one KFvorticity_Re{reynolds}_*.npy in {data_dir}, found {len(matches)}")
    return str(matches[0])


def split_train_val(num_trajectories: int, val_fraction: float) -> dict:
    num_val = max(1, round(num_trajectories * val_fraction))
    if num_val >= num_trajectories:
        raise ValueError(f"{num_trajectories} trajectories cannot hold {num_val} val")
    num_train = num_trajectories - num_val
    return {"train": list(range(num_train)), "val": list(range(num_train, num_trajectories))}


def split_train_val_test(num_trajectories: int, num_val: int, num_test: int) -> dict:
    num_train = num_trajectories - num_val - num_test
    if num_train <= 0:
        raise ValueError(f"{num_trajectories} trajectories cannot hold {num_val} val and {num_test} test")
    return {
        "train": list(range(num_train)),
        "val": list(range(num_train, num_train + num_val)),
        "test": list(range(num_train + num_val, num_trajectories)),
    }


class KolmogorovWindows(Dataset):
    """Every (history + future)-frame window of normalized vorticity trajectories (N, T, H, W) at one Reynolds number."""

    def __init__(self, vorticity: np.ndarray, condition: float, history: int, future: int, frame_stride: int = 1):
        self.vorticity = vorticity
        self.condition = torch.tensor([condition], dtype=torch.float32)
        self.history = history
        self.future = future
        self.frame_stride = frame_stride
        window_span = (history + future - 1) * frame_stride + 1
        self.starts_per_trajectory = vorticity.shape[1] - window_span + 1
        if self.starts_per_trajectory <= 0:
            raise ValueError("trajectories are shorter than one window")

    def __len__(self) -> int:
        return self.vorticity.shape[0] * self.starts_per_trajectory

    def __getitem__(self, index: int) -> tuple:
        trajectory_index, start = divmod(index, self.starts_per_trajectory)
        stop = start + (self.history + self.future) * self.frame_stride
        window = torch.from_numpy(self.vorticity[trajectory_index, start:stop:self.frame_stride])[..., None]
        return window[:self.history], window[self.history:], self.condition
