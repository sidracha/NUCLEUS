import torch
import torch.nn as nn
from rotary_embedding_torch import apply_rotary_emb


class QKNormAttention(nn.Module):
    """Projections, query/key RMS norm and rotary embedding shared by the space-time attention variants."""

    def __init__(self, embed_dim: int, num_heads: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim % 16 == 0

        self.input_head = nn.Linear(embed_dim, 3 * embed_dim, dtype=dtype, bias=False)
        self.output_head = nn.Linear(embed_dim, embed_dim, dtype=dtype, bias=False)
        self.qnorm = nn.RMSNorm(self.head_dim, dtype=dtype)
        self.knorm = nn.RMSNorm(self.head_dim, dtype=dtype)

    def project(self, x: torch.Tensor, freqs: torch.Tensor) -> tuple:
        """(b, t, h, w, embed) -> q, k, v of shape (b, t, h, w, heads, head_dim)."""
        b, t, h, w, _ = x.shape
        heads = self.input_head(x).view(b, t, h, w, self.num_heads, 3 * self.head_dim)
        q, k, v = heads.tensor_split(3, dim=-1)
        q = apply_rotary_emb(freqs, self.qnorm(q))
        k = apply_rotary_emb(freqs, self.knorm(k))
        return q, k, v

    def merge(self, output: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        b, t, h, w = output.shape[:4]
        return self.output_head(output.to(dtype).reshape(b, t, h, w, self.embed_dim))


def kernel_compatible(*tensors: torch.Tensor) -> tuple:
    # pre-Ampere GPUs (sm < 80) have no native bf16, so attention kernels run in fp16 there
    if tensors[0].is_cuda and tensors[0].dtype == torch.bfloat16 \
            and torch.cuda.get_device_capability(tensors[0].device)[0] < 8:
        return tuple(tensor.to(torch.float16) for tensor in tensors)
    return tensors
