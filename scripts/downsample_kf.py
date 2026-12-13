import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=pathlib.Path, required=True, help="(N, T, H, W) vorticity .npy")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--size", type=int, required=True, help="output height and width")
    parser.add_argument("--metadata", type=pathlib.Path, help="json describing the source, copied next to the output")
    return parser.parse_args()


def periodic_bicubic_resize(frames: np.ndarray, size: int) -> np.ndarray:
    """Antialiased bicubic resize of (T, H, W) frames on a periodic domain, as BubbleML's downsampling does."""
    height = frames.shape[-1]
    scale = height // size
    # the antialiasing kernel reaches 2 * scale source pixels; wrapping that margin keeps the domain periodic
    # instead of clamping its edges, and a multiple of scale keeps the output grid aligned
    margin = 4 * scale
    padded = F.pad(torch.tensor(frames)[:, None], (margin,) * 4, mode="circular")
    resized_size = size + 2 * (margin // scale)
    resized = F.interpolate(padded, size=(resized_size, resized_size), mode="bicubic", align_corners=False,
                            antialias=True)
    crop = margin // scale
    return resized[:, 0, crop:crop + size, crop:crop + size].numpy()


def downsample_file(input_path: pathlib.Path, output_path: pathlib.Path, size: int) -> tuple:
    source = np.load(input_path, mmap_mode="r")
    num_trajectories, num_frames, height, width = source.shape
    if height != width or height % size:
        raise ValueError(f"{height}x{width} cannot be downsampled evenly to {size}x{size}")
    output_shape = (num_trajectories, num_frames, size, size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # written trajectory by trajectory, so neither array is ever held in memory whole
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32, shape=output_shape)
    for index in range(num_trajectories):
        output[index] = periodic_bicubic_resize(np.asarray(source[index], dtype=np.float32), size)
        if (index + 1) % 20 == 0:
            print(f"{index + 1}/{num_trajectories} trajectories", flush=True)
    output.flush()
    return source.shape, output_shape


def write_metadata(metadata_path: pathlib.Path, output_path: pathlib.Path, input_path: pathlib.Path,
                   output_shape: tuple):
    with open(metadata_path, "r") as handle:
        metadata = json.load(handle)
    metadata.update({"source_file": str(input_path), "downsampling": "periodic antialiased bicubic",
                     "shape": list(output_shape)})
    with open(output_path.with_suffix(".json"), "w") as handle:
        json.dump(metadata, handle, indent=1)


def main():
    args = parse_args()
    input_shape, output_shape = downsample_file(args.input, args.output, args.size)
    if args.metadata is not None:
        write_metadata(args.metadata, args.output, args.input, output_shape)
    print(f"{input_shape} -> {output_shape}, saved to {args.output}")


if __name__ == "__main__":
    main()
