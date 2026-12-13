import numpy as np
import pytest

from nucleus.data.kolmogorov import (
    KolmogorovWindows, block_average, load_trajectories, reynolds_file, split_train_val, split_train_val_test,
)


def test_block_average_matches_manual_mean():
    frames = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    averaged = block_average(frames, 2)
    assert averaged.shape == (1, 2, 2)
    assert averaged[0, 0, 0] == pytest.approx(np.mean([0, 1, 4, 5]))


def test_split_puts_val_trajectories_last():
    splits = split_train_val(200, val_fraction=0.05)
    assert splits["train"] == list(range(190))
    assert splits["val"] == list(range(190, 200))


def test_split_rejects_too_few_trajectories():
    with pytest.raises(ValueError):
        split_train_val(1, val_fraction=0.5)


def test_three_way_split_puts_test_trajectories_last():
    splits = split_train_val_test(120, num_val=13, num_test=13)
    assert splits["train"] == list(range(94))
    assert splits["val"] == list(range(94, 107))
    assert splits["test"] == list(range(107, 120))


def test_three_way_split_rejects_too_few_trajectories():
    with pytest.raises(ValueError):
        split_train_val_test(10, num_val=5, num_test=5)


def test_reynolds_file_finds_the_matching_file(tmp_path):
    for name in ("KFvorticity_Re40_N2_T5.npy", "KFvorticity_Re500_N2_T5.npy"):
        np.save(tmp_path / name, np.zeros(1))
    assert reynolds_file(str(tmp_path), 40).endswith("KFvorticity_Re40_N2_T5.npy")
    with pytest.raises(FileNotFoundError):
        reynolds_file(str(tmp_path), 100)


def test_windows_are_consecutive_strided_frames():
    vorticity = np.arange(2 * 20, dtype=np.float32).reshape(2, 20, 1, 1)
    windows = KolmogorovWindows(vorticity, condition=0.5, history=4, future=4, frame_stride=2)
    # a window spans (4 + 4 - 1) * 2 + 1 = 15 frames, so a 20-frame trajectory has 6 starts
    assert len(windows) == 2 * 6
    context, target, condition = windows[windows.starts_per_trajectory + 1]
    assert context.shape == (4, 1, 1, 1)
    assert context[:, 0, 0, 0].tolist() == [21, 23, 25, 27]
    assert target[:, 0, 0, 0].tolist() == [29, 31, 33, 35]
    assert condition.tolist() == [0.5]


def test_load_trajectories_skips_and_downsamples(tmp_path):
    path = tmp_path / "kf.npy"
    np.save(path, np.random.rand(3, 10, 8, 8))
    loaded = load_trajectories(str(path), [0, 2], downsample=2, skip_frames=3)
    assert loaded.shape == (2, 7, 4, 4)
    assert loaded.dtype == np.float32
