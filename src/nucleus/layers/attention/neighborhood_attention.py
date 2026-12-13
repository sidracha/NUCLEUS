import torch
import natten

from .natten_configs import get_natten_config
from .qk_norm_attention import QKNormAttention, kernel_compatible


class NeighborhoodAttention(QKNormAttention):
    r"""
    This is similar to natten's NaighborhoodAttention2D,
    but includes additional query and key normalization.
    """
    def __init__(
        self,
        embed_dim,
        num_heads,
        kernel_size: int = 3,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__(embed_dim, num_heads, dtype)
        self.kernel_size = kernel_size

        natten.use_kv_parallelism_in_fused_na(mode=True)
        # Unrestricted may increase memory usage, but allows for better performance.
        natten.set_memory_usage_preference(pref='unrestricted')

    def forward(self, x, freqs):
        t = x.shape[1]
        q, k, v = self.project(x, freqs)
        output_dtype = q.dtype
        q, k, v = kernel_compatible(q, k, v)
        output = natten.functional.na3d(
            q,
            k,
            v,
            kernel_size=(t, self.kernel_size, self.kernel_size),
            dilation=1,
            **get_natten_config(x.device)
        )
        return self.merge(output, output_dtype)
