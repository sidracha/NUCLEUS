import argparse
import bisect
import json
import math
import pathlib
import time

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from nucleus.data.kolmogorov import KolmogorovWindows, load_trajectories, reynolds_file, split_train_val
from nucleus.layers.moe.topk_moe import TopkRouterWithBias
from nucleus.models.kolmogorov_moe import KolmogorovMoE, KolmogorovMoEFlowMatching
from nucleus.models.nucleus2_moe import Nucleus2MoEConfig
from nucleus.models.nucleus2_moe_fm import Nucleus2MoEFMConcatConfig
from nucleus.noise import LogUniformNoise

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FORMULATIONS = ("deterministic", "velocity", "residual", "corrector")
# same weights as the BubbleML training modules
LOAD_BALANCE_WEIGHT = 1e-5
Z_LOSS_WEIGHT = 1e-5
NORMALIZATION_TRAJECTORIES = 20
LOG_EVERY = 50
SNAPSHOT_FRAMES = (1, 10, 50, 100, 200, 300)
# the context corruption every BubbleML training module applies
CONTEXT_NOISE = LogUniformNoise(0.001, 5e-2, skip_prob=0.1)


def add_common_args(parser: argparse.ArgumentParser):
    """Model, training, rollout and logging options shared by every Kolmogorov training script."""
    parser.add_argument("--formulation", choices=FORMULATIONS, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--prior-checkpoint", help="deterministic checkpoint the corrector refines")
    parser.add_argument("--downsample", type=int, default=1)
    parser.add_argument("--skip-frames", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--history", type=int, default=4)
    parser.add_argument("--future", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--moe-dim", type=int, default=512)
    parser.add_argument("--attention", choices=("full", "neighborhood"), default="neighborhood")
    parser.add_argument("--flow-time-power", type=float, default=1.0)
    parser.add_argument("--noise-std", type=float, help="source noise scale; default: 1 for velocity, "
                        "measured residual std for residual, measured prior error std for corrector")
    parser.add_argument("--flow-steps", type=int, default=3)
    parser.add_argument("--context-noise", action=argparse.BooleanOptionalAction, default=False,
                        help="corrupt training context with log-uniform Gaussian noise, as the BubbleML modules do")
    parser.add_argument("--ar-rollout-schedule", type=int, nargs="+", default=[1],
                        help="prediction blocks unrolled per training step, one entry per milestone interval")
    parser.add_argument("--ar-rollout-milestones", type=int, nargs="*", default=[],
                        help="training steps at which the next --ar-rollout-schedule entry starts")
    parser.add_argument("--ar-context-euler-steps", type=int, default=4,
                        help="Euler steps for the flow models' own context predictions during rollout training")
    parser.add_argument("--keep-mean", action="store_true",
                        help="do not reset each predicted frame's domain-mean vorticity during rollouts")
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--rollout-frames", type=int, default=100)
    parser.add_argument("--rollout-trajectories", type=int, default=50, help="per evaluation set")
    parser.add_argument("--rollout-batch", type=int, default=10)
    parser.add_argument("--rollout-only", action="store_true", help="skip training and roll out best.pt")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb-project", default="kf-flow-matching")
    parser.add_argument("--wandb-entity", default="srachabathuni-uci")
    parser.add_argument("--run-name", help="wandb run name; defaults to the output folder name")
    parser.add_argument("--no-wandb", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="folder holding KFvorticity_Re<re>_*.npy files")
    parser.add_argument("--train-reynolds", type=int, nargs="+", default=[40, 500])
    parser.add_argument("--test-reynolds", type=int, nargs="+", default=[100])
    parser.add_argument("--val-fraction", type=float, default=0.05)
    add_common_args(parser)
    return parser.parse_args()


def model_config(args: argparse.Namespace) -> dict:
    return {
        "patch_size": args.patch_size, "embed_dim": args.embed_dim, "num_heads": args.heads,
        "processor_blocks": args.blocks, "num_experts": args.experts, "topk": args.topk,
        "moe_intermediate_dim": args.moe_dim, "patching": "Linear", "activation_dtype": "bfloat16",
        # checkpoints from before the option existed used neighborhood attention
        "attention": getattr(args, "attention", "neighborhood"),
    }


def build_model(args: argparse.Namespace) -> torch.nn.Module:
    config = model_config(args)
    if args.formulation == "deterministic":
        return KolmogorovMoE(Nucleus2MoEConfig(**config))
    # the corrector also sees the prior's forecast frames as context
    num_context_frames = args.history * (2 if args.formulation == "corrector" else 1)
    return KolmogorovMoEFlowMatching(Nucleus2MoEFMConcatConfig(**config, num_context_frames=num_context_frames))


def save_checkpoint(path: pathlib.Path, model: torch.nn.Module, args: argparse.Namespace, stats: dict):
    torch.save({"model": model.state_dict(), "args": vars(args), "stats": stats}, path)


def load_checkpoint(path: str, device: torch.device) -> tuple:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    args = argparse.Namespace(**checkpoint["args"])
    model = build_model(args).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), args, checkpoint["stats"]


def normalization_stats(args: argparse.Namespace) -> dict:
    samples = [load_trajectories(reynolds_file(args.data_dir, reynolds), list(range(NORMALIZATION_TRAJECTORIES)),
                                 args.downsample, args.skip_frames) for reynolds in args.train_reynolds]
    # Re spans an order of magnitude, so it conditions the model on a standardized log scale
    log_reynolds = np.log(args.train_reynolds)
    return {
        "mean": float(np.mean([sample.mean() for sample in samples])),
        "std": float(np.sqrt(np.mean([sample.var() for sample in samples]))),
        "log_reynolds_mean": float(log_reynolds.mean()),
        "log_reynolds_std": float(log_reynolds.std()) or 1.0,
    }


def reynolds_condition(reynolds: int, stats: dict) -> float:
    return (math.log(reynolds) - stats["log_reynolds_mean"]) / stats["log_reynolds_std"]


def load_normalized(args, reynolds: int, trajectory_indices: list, stats: dict) -> np.ndarray:
    vorticity = load_trajectories(reynolds_file(args.data_dir, reynolds), trajectory_indices, args.downsample,
                                  args.skip_frames)
    return (vorticity - stats["mean"]) / stats["std"]


def num_trajectories(args, reynolds: int) -> int:
    return np.load(reynolds_file(args.data_dir, reynolds), mmap_mode="r").shape[0]


def flow_time_like(batch_size: int, device: torch.device, power: float) -> torch.Tensor:
    return torch.rand(batch_size, 1, device=device) ** power


@torch.no_grad()
def prior_forecast(prior, context: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    forecast, _ = prior.step(context, condition)
    return forecast


def flow_endpoints(formulation: str, context, target, condition, prior, noise_std: float,
                   anchor: torch.Tensor | None = None) -> tuple:
    """Returns (conditioning frames, source z0, flow target z1). anchor: clean last frame for the residual target."""
    noise = noise_std * torch.randn_like(target)
    if formulation == "velocity":
        return context, noise, target
    if formulation == "residual":
        return context, noise, target - (context[:, -1:] if anchor is None else anchor)
    forecast = prior_forecast(prior, context, condition)
    return torch.cat([context, forecast], dim=1), forecast + noise, target


def router_aux_loss(moe_outputs: list) -> torch.Tensor:
    load_balance = sum(output.router_output.load_balance_loss for output in moe_outputs)
    z_loss = sum(output.router_output.z_loss for output in moe_outputs)
    return LOAD_BALANCE_WEIGHT * load_balance + Z_LOSS_WEIGHT * z_loss


@torch.no_grad()
def update_router_bias(model: torch.nn.Module, moe_outputs: list):
    routers = [module for module in model.modules() if isinstance(module, TopkRouterWithBias)]
    for router, output in zip(routers, moe_outputs):
        router.update_router_bias(output.router_output.tokens_per_expert)


def training_loss(model, prior, context, target, condition, args, noise_std: float,
                  anchor: torch.Tensor | None = None) -> tuple:
    if args.formulation == "deterministic":
        prediction, moe_outputs = model.step(context, condition)
        return F.mse_loss(prediction, target), moe_outputs
    frames, source, flow_target = flow_endpoints(args.formulation, context, target, condition, prior, noise_std,
                                                 anchor)
    flow_time = flow_time_like(context.shape[0], context.device, args.flow_time_power)
    blend = flow_time[:, :, None, None, None]
    interpolated = (1.0 - blend) * source + blend * flow_target
    velocity, moe_outputs = model.step(torch.cat([frames, interpolated], dim=1), condition, flow_time,
                                       T_in=frames.shape[1])
    return F.mse_loss(velocity, flow_target - source), moe_outputs


@torch.no_grad()
def integrate_rk4(model, frames: torch.Tensor, source: torch.Tensor, condition: torch.Tensor,
                  num_steps: int) -> torch.Tensor:
    step_size = 1.0 / num_steps

    def velocity_at(state: torch.Tensor, flow_time: float) -> torch.Tensor:
        flow_times = torch.full((state.shape[0], 1), flow_time, device=state.device)
        velocity, _ = model.step(torch.cat([frames, state], dim=1), condition, flow_times, T_in=frames.shape[1])
        return velocity

    state = source
    for step_index in range(num_steps):
        flow_time = step_index * step_size
        k1 = velocity_at(state, flow_time)
        k2 = velocity_at(state + 0.5 * step_size * k1, flow_time + 0.5 * step_size)
        k3 = velocity_at(state + 0.5 * step_size * k2, flow_time + 0.5 * step_size)
        k4 = velocity_at(state + step_size * k3, flow_time + step_size)
        state = state + (step_size / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return state


@torch.no_grad()
def predict_next(model, prior, context, condition, args, noise_std: float) -> torch.Tensor:
    if args.formulation == "deterministic":
        prediction, _ = model.step(context, condition)
        return prediction
    placeholder = torch.zeros(context.shape[0], args.future, *context.shape[2:], device=context.device)
    frames, source, _ = flow_endpoints(args.formulation, context, placeholder, condition, prior, noise_std)
    endpoint = integrate_rk4(model, frames, source, condition, args.flow_steps)
    return context[:, -1:] + endpoint if args.formulation == "residual" else endpoint


@torch.no_grad()
def rollout(model, prior, initial_context, condition, num_frames: int, args, noise_std: float,
            mean_level: float | None) -> torch.Tensor:
    frames = [initial_context]
    num_predicted = 0
    while num_predicted < num_frames:
        context = torch.cat(frames, dim=1)[:, -args.history:]
        forecast = predict_next(model, prior, context, condition, args, noise_std)
        if mean_level is not None:
            # vorticity on a periodic domain has an exactly conserved (zero) domain mean; without this
            # the model's small per-step mean errors accumulate into a large offset over the rollout
            forecast = forecast - forecast.mean(dim=(2, 3), keepdim=True) + mean_level
        frames.append(forecast)
        num_predicted += forecast.shape[1]
    return torch.cat(frames[1:], dim=1)[:, :num_frames]


def ar_steps_at(step: int, args) -> int:
    index = bisect.bisect_right(args.ar_rollout_milestones, step)
    return args.ar_rollout_schedule[min(index, len(args.ar_rollout_schedule) - 1)]


def training_future(args) -> int:
    """Target frames each training window must hold for the longest rollout in the schedule."""
    if args.formulation == "corrector":
        return args.future
    return args.future * max(args.ar_rollout_schedule)


@torch.no_grad()
def integrate_euler(model, frames: torch.Tensor, source: torch.Tensor, condition: torch.Tensor,
                    num_steps: int) -> torch.Tensor:
    state = source
    for step_index in range(num_steps):
        flow_times = torch.full((state.shape[0], 1), step_index / num_steps, device=state.device)
        velocity, _ = model.step(torch.cat([frames, state], dim=1), condition, flow_times, T_in=frames.shape[1])
        state = state + velocity / num_steps
    return state


@torch.no_grad()
def training_rollout_frames(model, context, condition, args, noise_std: float) -> torch.Tensor:
    """The model's own next block, fed back as context during rollout training (no gradient, as in BubbleML)."""
    if args.formulation == "deterministic":
        prediction, _ = model.step(context, condition)
        return prediction
    placeholder = torch.zeros(context.shape[0], args.future, *context.shape[2:], device=context.device)
    frames, source, _ = flow_endpoints(args.formulation, context, placeholder, condition, None, noise_std)
    endpoint = integrate_euler(model, frames, source, condition, args.ar_context_euler_steps)
    return context[:, -1:] + endpoint if args.formulation == "residual" else endpoint


def rollout_training_loss(model, prior, context, target, condition, args, noise_std: float,
                          ar_steps: int) -> tuple:
    """Mean data + router loss over ar_steps blocks, each predicted from the model's own earlier blocks."""
    if args.context_noise and args.formulation == "deterministic":
        # the deterministic BubbleML module corrupts the whole context once, before rolling out
        context = CONTEXT_NOISE(context)
    current, total_loss, all_moe_outputs = context, 0.0, []
    for block_index in range(ar_steps):
        block = target[:, block_index * args.future:(block_index + 1) * args.future]
        model_context = current
        if args.context_noise and block_index == 0 and args.formulation != "deterministic":
            # the flow matching modules corrupt only the ground-truth context, and keep the residual
            # target anchored on the clean last frame
            model_context = CONTEXT_NOISE(current)
        loss, moe_outputs = training_loss(model, prior, model_context, block, condition, args, noise_std,
                                          anchor=current[:, -1:])
        total_loss = total_loss + loss + router_aux_loss(moe_outputs)
        all_moe_outputs.append(moe_outputs)
        if block_index < ar_steps - 1:
            predicted = training_rollout_frames(model, current, condition, args, noise_std)
            current = torch.cat([current[:, args.future:], predicted], dim=1)
    return total_loss / ar_steps, all_moe_outputs


@torch.no_grad()
def measure_noise_std(args, loader, prior, device: torch.device) -> float:
    if args.noise_std is not None:
        return args.noise_std
    if args.formulation in ("deterministic", "velocity"):
        return 1.0
    errors = []
    for batch_index, (context, target, condition) in enumerate(loader):
        # rollout-training windows hold several blocks; the noise scale is set by the first
        context, target, condition = context.to(device), target[:, :args.future].to(device), condition.to(device)
        reference = context[:, -1:] if args.formulation == "residual" else prior_forecast(prior, context, condition)
        errors.append((target - reference).std().item())
        if batch_index == 20:
            break
    return float(np.mean(errors))


def lr_factor(step: int, warmup: int, total_steps: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def validation_loss(model, prior, loader, args, noise_std: float, device: torch.device, max_batches: int = 50):
    model.eval()
    # fixed noise and flow times keep val losses comparable across checks
    torch.manual_seed(args.seed + 1)
    losses = []
    for batch_index, (context, target, condition) in enumerate(loader):
        loss, _ = training_loss(model, prior, context.to(device), target.to(device), condition.to(device), args,
                                noise_std)
        losses.append(loss.item())
        if batch_index + 1 == max_batches:
            break
    model.train()
    return float(np.mean(losses))


def infinite(loader: DataLoader):
    while True:
        yield from loader


def window_datasets(args, stats: dict, splits: dict, split_name: str) -> list:
    future = training_future(args) if split_name == "train" else args.future
    return [KolmogorovWindows(load_normalized(args, reynolds, splits[reynolds][split_name], stats),
                              reynolds_condition(reynolds, stats), args.history, future, args.frame_stride)
            for reynolds in args.train_reynolds]


def balanced_loader(datasets: list, args) -> DataLoader:
    # every training Re is drawn equally often, whatever its trajectory count
    weights = torch.cat([torch.full((len(dataset),), 1.0 / len(dataset)) for dataset in datasets])
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return DataLoader(ConcatDataset(datasets), args.batch_size, sampler=sampler, drop_last=True,
                      num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)


def train(args, model, prior, splits: dict, stats: dict, device: torch.device) -> float:
    train_loader = balanced_loader(window_datasets(args, stats, splits, "train"), args)
    val_loader = balanced_loader(window_datasets(args, stats, splits, "val"), args)
    return fit(args, model, prior, train_loader, val_loader, stats, device)


def fit(args, model, prior, train_loader: DataLoader, val_loader: DataLoader, stats: dict,
        device: torch.device) -> float:
    noise_std = measure_noise_std(args, train_loader, prior, device)
    stats["noise_std"] = noise_std
    print(f"train windows {len(train_loader.dataset)}, val windows {len(val_loader.dataset)}, "
          f"noise_std {noise_std:.4f}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, args.warmup, args.steps))
    best_val = float("inf")
    start_time = time.time()
    model.train()
    for step, (context, target, condition) in zip(range(args.steps), infinite(train_loader)):
        ar_steps = 1 if args.formulation == "corrector" else ar_steps_at(step, args)
        loss, all_moe_outputs = rollout_training_loss(model, prior, context.to(device, non_blocking=True),
                                                      target.to(device, non_blocking=True), condition.to(device),
                                                      args, noise_std, ar_steps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        for moe_outputs in all_moe_outputs:
            update_router_bias(model, moe_outputs)
        if (step + 1) % LOG_EVERY == 0:
            wandb.log({"train/loss": loss.item(), "train/lr": scheduler.get_last_lr()[0], "train/ar_steps": ar_steps},
                      step=step + 1)
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            val = validation_loss(model, prior, val_loader, args, noise_std, device)
            wandb.log({"val/loss": val, "train/minutes": (time.time() - start_time) / 60}, step=step + 1)
            print(f"step {step + 1} train {loss.item():.4e} val {val:.4e} lr {scheduler.get_last_lr()[0]:.2e} "
                  f"{(time.time() - start_time) / 60:.1f} min", flush=True)
            save_checkpoint(args.output_dir / "last.pt", model, args, stats)
            if val < best_val:
                best_val = val
                save_checkpoint(args.output_dir / "best.pt", model, args, stats)
    return noise_std


def evaluation_sets(args, splits: dict) -> dict:
    """name -> (Re, trajectory indices): every held-out Re, plus the val trajectories of each training Re."""
    sets = {f"re{reynolds}_heldout": (reynolds, list(range(min(args.rollout_trajectories,
                                                                  num_trajectories(args, reynolds)))))
            for reynolds in args.test_reynolds}
    sets.update({f"re{reynolds}_val": (reynolds, splits[reynolds]["val"][:args.rollout_trajectories])
                 for reynolds in args.train_reynolds})
    return sets


def evaluate_set(args, model, prior, name: str, reynolds: int, trajectory_indices: list, stats: dict,
                 noise_std: float, device: torch.device):
    ground_truth = load_normalized(args, reynolds, trajectory_indices, stats)
    rollout_and_save(args, model, prior, name, ground_truth, reynolds_condition(reynolds, stats), trajectory_indices,
                     stats, noise_std, device, reynolds=reynolds)


def rollout_and_save(args, model, prior, name: str, ground_truth: np.ndarray, condition_value: float,
                     trajectory_indices: list, stats: dict, noise_std: float, device: torch.device, **extra):
    """Rolls out normalized (N, T, H, W) trajectories from their first frames, then saves, prints and logs."""
    torch.manual_seed(args.seed)
    ground_truth = ground_truth[:, ::args.frame_stride]
    num_frames = min(args.rollout_frames, ground_truth.shape[1] - args.history)
    # zero physical vorticity, expressed in normalized units
    mean_level = None if args.keep_mean else -stats["mean"] / stats["std"]
    predictions = []
    for chunk_start in range(0, len(ground_truth), args.rollout_batch):
        chunk = torch.from_numpy(ground_truth[chunk_start:chunk_start + args.rollout_batch, :args.history, ..., None])
        condition = torch.full((len(chunk), 1), condition_value, device=device)
        frames = rollout(model, prior, chunk.to(device), condition, num_frames, args, noise_std, mean_level)
        predictions.append(frames[..., 0].cpu().numpy())
    prediction = np.concatenate(predictions) * stats["std"] + stats["mean"]
    truth = ground_truth[:, args.history:args.history + num_frames] * stats["std"] + stats["mean"]
    mae = np.abs(prediction - truth).mean(axis=(0, 2, 3)) / stats["std"]
    np.savez_compressed(args.output_dir / f"rollout_{name}.npz", prediction=prediction, ground_truth=truth,
                        trajectories=np.array(trajectory_indices), normalized_mae=mae, **extra)
    summary = ", ".join(f"frame {frame}: {mae[frame - 1]:.4f}" for frame in SNAPSHOT_FRAMES if frame <= num_frames)
    print(f"{name} normalized MAE  {summary}", flush=True)
    log_rollout(name, mae, prediction[0], truth[0])


def snapshot_figure(prediction: np.ndarray, truth: np.ndarray, frames: list):
    figure, axes = plt.subplots(2, len(frames), figsize=(2.2 * len(frames), 4.6), squeeze=False)
    limit = np.abs(truth).max()
    for column, frame in enumerate(frames):
        for row, (label, field) in enumerate((("truth", truth), ("prediction", prediction))):
            axis = axes[row, column]
            axis.imshow(field[frame - 1], cmap="RdBu_r", vmin=-limit, vmax=limit, origin="lower")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(f"{label}, frame {frame}", fontsize=8)
    figure.tight_layout()
    return figure


def log_rollout(name: str, mae: np.ndarray, prediction: np.ndarray, truth: np.ndarray):
    table = wandb.Table(data=[[frame + 1, value] for frame, value in enumerate(mae)], columns=["frame", "mae"])
    frames = [frame for frame in SNAPSHOT_FRAMES if frame <= len(mae)]
    figure = snapshot_figure(prediction, truth, frames)
    wandb.log({
        f"rollout/{name}/mae_curve": wandb.plot.line(table, "frame", "mae", title=f"{name} normalized MAE"),
        f"rollout/{name}/snapshots": wandb.Image(figure),
        **{f"rollout/{name}/mae_frame{frame}": float(mae[frame - 1]) for frame in frames},
    })
    plt.close(figure)


def prepare_stats(args, prior_stats: dict | None) -> dict:
    # the corrector must normalize and condition exactly like the prior it refines
    source = prior_stats or normalization_stats(args)
    return {key: source[key] for key in ("mean", "std", "log_reynolds_mean", "log_reynolds_std")}


def init_wandb(args):
    wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.run_name or args.output_dir.name,
               dir=str(args.output_dir), config={**vars(args), "output_dir": str(args.output_dir)},
               mode="disabled" if args.no_wandb else None)


def load_prior(args, device: torch.device) -> tuple:
    if args.formulation != "corrector":
        return None, None
    if args.prior_checkpoint is None:
        raise ValueError("--prior-checkpoint is required for the corrector")
    prior, _, prior_stats = load_checkpoint(args.prior_checkpoint, device)
    prior.requires_grad_(False)
    return prior, prior_stats


def build_and_record_model(args, device: torch.device) -> torch.nn.Module:
    model = build_model(args).to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters: {num_parameters / 1e6:.1f}M", flush=True)
    wandb.config.update({"num_parameters": num_parameters})
    with open(args.output_dir / "args.json", "w") as handle:
        json.dump({**vars(args), "output_dir": str(args.output_dir)}, handle, indent=2)
    return model


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = {reynolds: split_train_val(num_trajectories(args, reynolds), args.val_fraction)
              for reynolds in args.train_reynolds}
    print({f"re{reynolds}": {name: f"{indices[0]}-{indices[-1]}" for name, indices in split.items()}
           for reynolds, split in splits.items()}, f"held out: {args.test_reynolds}", flush=True)
    init_wandb(args)
    prior, prior_stats = load_prior(args, device)

    if args.rollout_only:
        model, _, stats = load_checkpoint(str(args.output_dir / "best.pt"), device)
        noise_std = stats["noise_std"]
    else:
        stats = prepare_stats(args, prior_stats)
        model = build_and_record_model(args, device)
        noise_std = train(args, model, prior, splits, stats, device)
        model, _, _ = load_checkpoint(str(args.output_dir / "best.pt"), device)
    for name, (reynolds, trajectory_indices) in evaluation_sets(args, splits).items():
        evaluate_set(args, model, prior, name, reynolds, trajectory_indices, stats, noise_std, device)
    wandb.finish()


if __name__ == "__main__":
    main()
