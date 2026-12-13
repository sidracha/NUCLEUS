import torch
import torch.nn.functional as F

from .qk_norm_attention import QKNormAttention, kernel_compatible


class FullAttention(QKNormAttention):
    """Every token attends to every other token across all frames; same parameters as NeighborhoodAttention."""

    def forward(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        b, t, h, w, _ = x.shape
        q, k, v = self.project(x, freqs)
        output_dtype = q.dtype
        # (b, t, h, w, heads, d) -> (b, heads, t*h*w, d), the layout scaled_dot_product_attention expects
        q, k, v = (tensor.reshape(b, t * h * w, self.num_heads, self.head_dim).transpose(1, 2)
                   for tensor in kernel_compatible(q, k, v))
        output = F.scaled_dot_product_attention(q, k, v)
        return self.merge(output.transpose(1, 2).reshape(b, t, h, w, self.num_heads, self.head_dim), output_dtype)
