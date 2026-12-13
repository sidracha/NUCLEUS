from dataclasses import dataclass
from typing import Optional, Tuple

import einops
import torch

from nucleus.layers.patching import LinearEmbed
from nucleus.models._api import register_model
from nucleus.models.nucleus2_moe import _config_from_dict
from nucleus.models.nucleus2_moe_fm import Nucleus2MoEFMConcatConfig, Nucleus2MoEFlowMatchingConcat


@dataclass
class Nucleus2MoEFMPriorConfig(Nucleus2MoEFMConcatConfig):
    # frames forecast by the frozen prior model; must equal future_time_window
    num_prior_frames: int = 4


def _prior_config_from_dict(config_dict: dict) -> Nucleus2MoEFMPriorConfig:
    return _config_from_dict(config_dict, Nucleus2MoEFMPriorConfig)


@register_model("nucleus2_moe_fm_prior")
class Nucleus2MoEFlowMatchingPrior(Nucleus2MoEFlowMatchingConcat):
    """
    Corrector for prior-conditioned flow matching. Input along time is
    [context (num_context_frames), prior forecast (num_prior_frames), zt (T_out)];
    every zt token carries all context and prior frames in its channels.
    """
    config_class = Nucleus2MoEFMPriorConfig
    config_from_dict = staticmethod(_prior_config_from_dict)

    def __init__(self, config: Nucleus2MoEFMPriorConfig):
        super().__init__(config)
        num_fields = len(self.expected_fields)
        # the parent's embed only has room for the context channels
        self.embed = LinearEmbed(
            patch_size=config.patch_size,
            in_channels=num_fields * (1 + self.num_conditioning_frames)
            + (config.num_condition_channels if self.concatenates_condition else 0),
            embed_dim=config.embed_dim,
            dtype=self.embed_dtype,
        )

    @property
    def num_conditioning_frames(self) -> int:
        return self.config.num_context_frames + self.config.num_prior_frames

    def _network_frames(self, input: torch.Tensor, num_conditioning_frames: int,
                        condition: Optional[torch.Tensor]) -> Tuple[torch.Tensor, int]:
        if num_conditioning_frames != self.num_conditioning_frames:
            raise ValueError(
                f"model was built for {self.num_conditioning_frames} context + prior frames, "
                f"got {num_conditioning_frames}"
            )
        conditioning = input[:, :num_conditioning_frames]
        noisy_frames = input[:, num_conditioning_frames:]
        conditioning_channels = einops.rearrange(conditioning, "b t h w c -> b 1 h w (t c)")
        conditioning_channels = conditioning_channels.expand(-1, noisy_frames.shape[1], -1, -1, -1)
        channels = [noisy_frames, conditioning_channels]
        if condition is not None:
            channels.append(condition[:, None].expand(-1, noisy_frames.shape[1], -1, -1, -1))
        return torch.cat(channels, dim=-1), 0
