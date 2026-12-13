import argparse
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUND_TRUTH_COLOR = "#2b2b2b"
# categorical slots 1-4 of the reference palette, in fixed order
MODEL_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
# chaotic rollouts lose the true trajectory after a few dozen frames: pointwise error is judged before that,
# statistics after it
EARLY_FRAMES = 50
SPECTRUM_MAX_WAVENUMBER = 31
HISTOGRAM_BINS = np.linspace(-6, 6, 61)


def wavenumber_grid(size: int) -> tuple:
    wavenumbers = np.fft.fftfreq(size, d=1.0 / size)
    wavenumber_y, wavenumber_x = np.meshgrid(wavenumbers, wavenumbers, indexing="ij")
    return wavenumber_x, wavenumber_y


def energy_spectrum(vorticity: np.ndarray) -> np.ndarray:
    """Shell-summed kinetic energy E(k) of (..., H, W) vorticity on a periodic grid, averaged over leading axes."""
    size = vorticity.shape[-1]
    wavenumber_x, wavenumber_y = wavenumber_grid(size)
    magnitude_squared = wavenumber_x**2 + wavenumber_y**2
    vorticity_hat = np.fft.fft2(vorticity) / size**2
    # |u_hat|^2 = |omega_hat|^2 / |k|^2 for a divergence-free velocity, so energy follows from vorticity alone
    energy_density = 0.5 * np.abs(vorticity_hat) ** 2 / np.where(magnitude_squared == 0, np.inf, magnitude_squared)
    shells = np.rint(np.sqrt(magnitude_squared)).astype(int)
    density = energy_density.reshape(-1, size * size).mean(axis=0)
    return np.bincount(shells.ravel(), weights=density, minlength=SPECTRUM_MAX_WAVENUMBER + 1)[
        1:SPECTRUM_MAX_WAVENUMBER + 1]


def enstrophy(vorticity: np.ndarray) -> np.ndarray:
    fluctuation = vorticity - vorticity.mean(axis=(-2, -1), keepdims=True)
    return 0.5 * (fluctuation**2).mean(axis=(0, 2, 3))


def palinstrophy(vorticity: np.ndarray) -> np.ndarray:
    gradient_y = np.roll(vorticity, -1, axis=-2) - np.roll(vorticity, 1, axis=-2)
    gradient_x = np.roll(vorticity, -1, axis=-1) - np.roll(vorticity, 1, axis=-1)
    return 0.125 * (gradient_x**2 + gradient_y**2).mean(axis=(0, 2, 3))


def correlation_with_truth(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    def standardized(field):
        centered = field - field.mean(axis=(-2, -1), keepdims=True)
        return centered / np.sqrt((centered**2).mean(axis=(-2, -1), keepdims=True))
    return (standardized(prediction) * standardized(truth)).mean(axis=(-2, -1)).mean(axis=0)


def forcing_profile(vorticity: np.ndarray) -> np.ndarray:
    # Kolmogorov forcing varies along x only, so its mean flow shows up after averaging over y, time and trajectories
    return vorticity.mean(axis=(0, 1, 2))


def normalized_mae(prediction: np.ndarray, truth: np.ndarray, truth_std: float) -> np.ndarray:
    return np.abs(prediction - truth).mean(axis=(0, 2, 3)) / truth_std


def rollout_statistics(vorticity: np.ndarray, truth_std: float, late_window: slice) -> dict:
    late = vorticity[:, late_window]
    return {
        "enstrophy": enstrophy(vorticity),
        "palinstrophy": palinstrophy(vorticity),
        "spectrum": energy_spectrum(late),
        "histogram": np.histogram(late / truth_std, bins=HISTOGRAM_BINS, density=True)[0],
        "profile": forcing_profile(late),
    }


def load_set(log_dir: pathlib.Path, models: dict, set_name: str, late_window: slice) -> tuple:
    statistics, truth_statistics = {}, None
    for label, run in models.items():
        with np.load(log_dir / run / f"rollout_{set_name}.npz") as archive:
            prediction, truth = archive["prediction"], archive["ground_truth"]
        if truth_statistics is None:
            truth_std = float(truth.std())
            truth_statistics = rollout_statistics(truth, truth_std, late_window)
        statistics[label] = rollout_statistics(prediction, truth_std, late_window)
        statistics[label]["correlation"] = correlation_with_truth(prediction, truth)
        statistics[label]["mae"] = normalized_mae(prediction, truth, truth_std)
    return truth_statistics, statistics


def summary_row(model: dict, truth: dict, late_window: slice) -> dict:
    late = late_window
    positive = truth["spectrum"] > 0
    return {
        f"MAE 1-{EARLY_FRAMES}": model["mae"][:EARLY_FRAMES].mean(),
        "MAE@10": model["mae"][9],
        "corr@10": model["correlation"][9],
        "profile err": np.abs(model["profile"] - truth["profile"]).mean() / np.abs(truth["profile"]).mean(),
        "enstrophy ratio": model["enstrophy"][late].mean() / truth["enstrophy"][late].mean(),
        "spectrum log10 err": np.abs(np.log10(model["spectrum"][positive] / truth["spectrum"][positive])).mean(),
        "palinstrophy ratio": model["palinstrophy"][late].mean() / truth["palinstrophy"][late].mean(),
    }


def style_axis(axis, title: str, xlabel: str, ylabel: str):
    axis.set_title(title, loc="left", fontsize=10)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(color="#e4e3dc", linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)


def plot_curve(axis, x_values, y_values, label: str, color: str):
    width = 2.0 if color == GROUND_TRUTH_COLOR else 1.5
    axis.plot(x_values, y_values, color=color, linewidth=width, label=label)


def plot_set(set_name: str, truth: dict, statistics: dict, output_dir: pathlib.Path, late_window: slice):
    figure, axes = plt.subplots(2, 3, figsize=(14, 7.5), layout="constrained")
    frames = np.arange(1, len(truth["enstrophy"]) + 1)
    wavenumbers = np.arange(1, SPECTRUM_MAX_WAVENUMBER + 1)
    bin_centers = 0.5 * (HISTOGRAM_BINS[1:] + HISTOGRAM_BINS[:-1])
    curves = [("Ground truth", truth, GROUND_TRUTH_COLOR)] + [
        (label, stats, color) for (label, stats), color in zip(statistics.items(), MODEL_COLORS)]
    for label, stats, color in curves:
        if "mae" in stats:
            plot_curve(axes[0, 0], frames, stats["mae"], label, color)
        plot_curve(axes[0, 1], frames, stats["enstrophy"], label, color)
        plot_curve(axes[0, 2], frames, stats["palinstrophy"], label, color)
        plot_curve(axes[1, 0], wavenumbers, stats["spectrum"], label, color)
        plot_curve(axes[1, 1], bin_centers, stats["histogram"], label, color)
        plot_curve(axes[1, 2], np.arange(len(stats["profile"])), stats["profile"], label, color)
    style_axis(axes[0, 0], "Normalized MAE", "rollout frame", "MAE / σ_truth")
    style_axis(axes[0, 1], "Enstrophy  ½⟨ω²⟩", "rollout frame", "")
    style_axis(axes[0, 2], "Palinstrophy  ½⟨|∇ω|²⟩ (filament sharpness)", "rollout frame", "")
    window_text = f"frames {late_window.start + 1}–{late_window.stop}"
    style_axis(axes[1, 0], f"Energy spectrum, {window_text}", "wavenumber k", "E(k)")
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_yscale("log")
    style_axis(axes[1, 1], f"Vorticity histogram, {window_text}", "ω / σ_truth", "density")
    axes[1, 1].set_yscale("log")
    style_axis(axes[1, 2], f"Time-mean vorticity across x, {window_text}", "grid column x", "⟨ω⟩")
    axes[0, 1].legend(frameon=False, fontsize=8)
    figure.suptitle(set_name.replace("_", " "), fontsize=13)
    figure.savefig(output_dir / f"{set_name}.png", dpi=110)
    plt.close(figure)


def parse_models(model_args: list) -> dict:
    return dict(model_arg.split("=", 1) for model_arg in model_args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=pathlib.Path, default=pathlib.Path("/share/crsp/lab/amowli/srachaba/kf_logs"))
    parser.add_argument("--model", action="append", required=True, help="label=run folder, repeatable")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--sets", nargs="+", default=["test"], help="rollout_<set>.npz files to analyze")
    parser.add_argument("--late-frames", type=int, nargs=2, default=[50, 300],
                        help="first and last rollout frame of the window the statistics are averaged over")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = parse_models(args.model)
    late_window = slice(args.late_frames[0] - 1, args.late_frames[1])
    for set_name in args.sets:
        truth, statistics = load_set(args.log_dir, models, set_name, late_window)
        plot_set(set_name, truth, statistics, args.output_dir, late_window)
        print(f"\n== {set_name}")
        for label, stats in statistics.items():
            row = summary_row(stats, truth, late_window)
            print(f"  {label:24} " + "  ".join(f"{key} {value:6.3f}" for key, value in row.items()), flush=True)


if __name__ == "__main__":
    main()
