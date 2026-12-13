import pathlib

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from inf_fm import load_test_case, noise_std_from_cfg, rollout_condition, save_case
from nucleus.data.normalize import get_normalizer
from nucleus.models import load_model_from_checkpoint
from nucleus.models.prior_flow_matching_module import load_frozen_prior
from nucleus.utils.set_fp32_precision import set_fp32_precision
from nucleus.utils.sdf_reinit import sdf_reinit_sussman


def source_noise(noise_std, like: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    raw = torch.randn(like.shape, device=like.device, generator=generator)
    if isinstance(noise_std, (list, tuple)):
        return torch.tensor(noise_std, device=like.device, dtype=raw.dtype) * raw
    return noise_std * raw


@torch.inference_mode()
def integrate_prior_flow(model, context, prior_forecast, sim_params, num_flow_steps: int,
                         generator: torch.Generator, noise_std, condition, solver: str) -> torch.Tensor:
    conditioning = torch.cat([context, prior_forecast], dim=1)
    num_conditioning_frames = conditioning.shape[1]
    batch_size = context.shape[0]
    step_size = 1.0 / num_flow_steps

    def velocity_at(state: torch.Tensor, flow_time: float) -> torch.Tensor:
        flow_time_tensor = torch.full((batch_size, 1), flow_time, device=context.device)
        model_input = torch.cat([conditioning, state], dim=1)
        velocity, _ = model.step(model_input, sim_params, flow_time_tensor,
                                 T_in=num_conditioning_frames, condition=condition)
        return velocity

    state = prior_forecast + source_noise(noise_std, prior_forecast, generator)
    for step_index in range(num_flow_steps):
        flow_time = step_index * step_size
        if solver == "rk4":
            k1 = velocity_at(state, flow_time)
            k2 = velocity_at(state + 0.5 * step_size * k1, flow_time + 0.5 * step_size)
            k3 = velocity_at(state + 0.5 * step_size * k2, flow_time + 0.5 * step_size)
            k4 = velocity_at(state + step_size * k3, flow_time + step_size)
            state = state + (step_size / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            state = state + step_size * velocity_at(state, flow_time)
    return state


def rollout(model, prior, ground_truth: torch.Tensor, sim_params_dict: dict, normalizer, cfg: DictConfig) -> torch.Tensor:
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    bulk_temp = sim_params_dict["bulk_temp"]
    sim_params = model._normalized_sim_params(sim_params_dict, normalizer, device, batch_size=1)
    condition = rollout_condition(model, sim_params_dict, normalizer, ground_truth.shape, device)

    _, _, width, _ = ground_truth.shape
    dx = (sim_params_dict["x_max"] - sim_params_dict["x_min"]) / width

    initial_window = slice(cfg.start_time, cfg.start_time + cfg.history_time_window)
    trajectory = ground_truth[initial_window][None].to(device)
    while trajectory.shape[1] < cfg.trajectory_steps:
        context = normalizer.normalize(trajectory[:, -cfg.history_time_window:], bulk_temp)
        with torch.inference_mode():
            prior_forecast, _ = prior.step(context, sim_params, condition=condition)
        normalized_forecast = integrate_prior_flow(
            model, context, prior_forecast, sim_params, cfg.num_flow_steps, generator,
            noise_std_from_cfg(cfg.model_cfg), condition, cfg.get("solver", "rk4"),
        )
        forecast = normalizer.unnormalize(normalized_forecast, bulk_temp)
        # reinitialize SDF in physical space so ||∇φ||≈1 is maintained across windows
        forecast[..., 0] = sdf_reinit_sussman(forecast[..., 0], dx=dx, n_iter=5)
        trajectory = torch.cat([trajectory, forecast], dim=1)

    return trajectory[0, :cfg.trajectory_steps].cpu()


@hydra.main(version_base=None, config_path="../config", config_name="inference_fm")
def main(cfg: DictConfig):
    set_fp32_precision()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model_from_checkpoint(
        cfg.checkpoint_path,
        map_location=device,
        model_cfg=OmegaConf.to_container(cfg.model_cfg, resolve=True),
    ).to(device).eval()
    prior = load_frozen_prior(cfg.model_cfg.prior_ckpt_path).to(device)
    normalizer = get_normalizer(OmegaConf.to_container(cfg.normalizer_cfg, resolve=True))

    # overridable so sampler variants (e.g. more flow steps) don't overwrite a seed's default rollouts
    rollout_dir_name = cfg.get("rollout_dir_name", f"rollouts_fm_prior_seed{cfg.seed}")
    save_root = pathlib.Path(cfg.checkpoint_path).parent / rollout_dir_name
    save_root.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, f=save_root / "config.yaml")

    for test_file_path in cfg.data_cfg.test_paths:
        ground_truth, sim_params_dict = load_test_case(test_file_path)
        prediction = rollout(model, prior, ground_truth, sim_params_dict, normalizer, cfg)
        target = ground_truth[cfg.start_time: cfg.start_time + cfg.trajectory_steps]
        save_case(save_root, cfg, sim_params_dict, prediction, target)


if __name__ == "__main__":
    # pylint: disable=no-value-for-parameter
    main()
