import torch
import torch.nn as nn
import torch.nn.functional as F

from nucleus.data.batching import CollatedBatch
from nucleus.data.conditioning import condition_map_kind
from nucleus.models import load_model_from_checkpoint
from nucleus.models.flow_matching_module import FlowMatchingModule, FlowPrediction, remaining_flow_time


def load_frozen_prior(checkpoint_path: str) -> nn.Module:
    prior = load_model_from_checkpoint(checkpoint_path, map_location="cpu")
    prior.requires_grad_(False)
    return prior.eval()


def source_noise_scale(noise_std, device: torch.device):
    if isinstance(noise_std, torch.Tensor):
        return noise_std.to(device)[None, None, None, None, :]
    return noise_std


class PriorFlowMatchingModule(FlowMatchingModule):
    """
    flow matching from a frozen deterministic prior's forecast to the target:
        z0 = prior(context) + noise_std * eps
        zt = (1-t) * z0 + t * target,   v* = target - z0
    noise_std must be > 0: a point-mass source makes the flow deterministic, and it
    collapses to the conditional mean like any regression model.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.residual:
            raise ValueError("prior flow matching flows to the full target field; set residual: false")
        if self.prediction_target != "velocity":
            raise ValueError("prior flow matching only supports prediction_target: velocity")
        ar_schedule = self.model_cfg.get("ar_rollout_schedule", [self.model_cfg.get("ar_rollout_steps", 1)])
        if max(ar_schedule) > 1:
            raise ValueError("prior flow matching does not support AR rollout training yet")
        self.prior = load_frozen_prior(self.model_cfg["prior_ckpt_path"])
        if condition_map_kind(self.prior.config) != condition_map_kind(self.model.config):
            raise ValueError("prior and corrector must use the same condition maps")

    def train(self, mode: bool = True):
        super().train(mode)
        # Lightning flips every submodule to train mode each epoch; drop-path must stay off in the prior
        self.prior.eval()
        return self

    @torch.no_grad()
    def _prior_forecast(self, batch: CollatedBatch) -> torch.Tensor:
        forecast, _ = self.prior.step(batch.input, batch.sim_params_tensor, condition=batch.condition)
        return forecast

    def _sample_flow(self, batch: CollatedBatch, flow_time_power: float = 1.0, clean_anchor=None):
        target = batch.target
        prior_forecast = self._prior_forecast(batch)
        source = prior_forecast + source_noise_scale(self.noise_std, target.device) * torch.randn_like(target)
        flow_time = torch.rand(target.shape[0], device=target.device, dtype=target.dtype) ** flow_time_power
        flow_time_bcast = flow_time[:, None, None, None, None]
        zt = (1.0 - flow_time_bcast) * source + flow_time_bcast * target
        model_input = torch.cat([batch.input, prior_forecast, zt], dim=1)
        return model_input, flow_time[:, None], target - source

    def _predict(self, batch: CollatedBatch, flow_time_power: float = 1.0, clean_anchor=None) -> FlowPrediction:
        model_input, flow_time, v_target = self._sample_flow(batch, flow_time_power)
        num_conditioning_frames = model_input.shape[1] - batch.target.shape[1]
        v_pred, moe_outputs = self.model.step(
            model_input, batch.sim_params_tensor, flow_time, T_in=num_conditioning_frames,
            condition=batch.condition,
        )
        zt = model_input[:, num_conditioning_frames:]
        remaining = remaining_flow_time(flow_time)
        return FlowPrediction(
            flow_time, v_pred, v_target,
            delta_pred=zt + remaining * v_pred, delta=zt + remaining * v_target, moe_outputs=moe_outputs,
        )

    def validation_step(self, batch: CollatedBatch, batch_idx: int) -> torch.Tensor:
        loss = super().validation_step(batch, batch_idx)
        # the corrector's endpoint error (val/endpoint_mse) has to beat this to be worth having
        self.default_log("val/prior_mse", F.mse_loss(self._prior_forecast(batch), batch.target))
        return loss
