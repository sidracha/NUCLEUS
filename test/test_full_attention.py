import torch
from rotary_embedding_torch import RotaryEmbedding

from nucleus.layers.attention import FullAttention
from nucleus.models.nucleus2_moe import Nucleus2MoE, Nucleus2MoEConfig


def rotary_freqs(head_dim: int, frames: int, height: int, width: int) -> torch.Tensor:
    # same construction and broadcast layout as Nucleus2MoE
    rotary = RotaryEmbedding(dim=head_dim // 3, freqs_for="pixel", max_freq=256, seq_before_head_dim=True)
    return rotary.get_axial_freqs(frames, height, width)[None, :, :, :, None, :]


def test_full_attention_matches_explicit_softmax_attention():
    torch.manual_seed(0)
    attention = FullAttention(embed_dim=32, num_heads=2, dtype=torch.float32)
    tokens = torch.randn(2, 3, 4, 5, 32)
    freqs = rotary_freqs(16, 3, 4, 5)

    q, k, v = attention.project(tokens, freqs)
    q, k, v = (tensor.reshape(2, 60, 2, 16).transpose(1, 2) for tensor in (q, k, v))
    weights = torch.softmax(q @ k.transpose(-1, -2) / 16 ** 0.5, dim=-1)
    expected = attention.output_head((weights @ v).transpose(1, 2).reshape(2, 3, 4, 5, 32))

    assert torch.allclose(attention(tokens, freqs), expected, atol=1e-5)


def test_every_output_token_depends_on_every_input_token():
    attention = FullAttention(embed_dim=32, num_heads=2, dtype=torch.float32)
    tokens = torch.randn(1, 2, 8, 8, 32, requires_grad=True)
    attention(tokens, rotary_freqs(16, 2, 8, 8))[0, 0, 0, 0].sum().backward()
    assert (tokens.grad.abs().sum(dim=-1) > 0).all()


def test_config_selects_full_attention():
    config = Nucleus2MoEConfig(patch_size=4, embed_dim=32, num_heads=2, processor_blocks=1, num_experts=2, topk=1,
                               moe_intermediate_dim=16, patching="Linear", attention="full")
    model = Nucleus2MoE(config)
    assert all(isinstance(block.attention, FullAttention) for block in model.blocks)


def test_flow_time_reaches_the_output():
    from nucleus.models.kolmogorov_moe import KolmogorovMoEFlowMatching
    from nucleus.models.nucleus2_moe_fm import Nucleus2MoEFMConcatConfig

    torch.manual_seed(0)
    config = Nucleus2MoEFMConcatConfig(patch_size=4, embed_dim=32, num_heads=2, processor_blocks=2, num_experts=2,
                                       topk=1, moe_intermediate_dim=16, patching="Linear", attention="full",
                                       num_context_frames=2)
    model = KolmogorovMoEFlowMatching(config)
    # adaLN modulations and gates start at zero, which hides the conditioning until training moves them
    for name, parameter in model.named_parameters():
        if "modulation" in name or "gate_" in name:
            torch.nn.init.normal_(parameter, std=0.1)
    frames = torch.randn(1, 4, 16, 16, 1)
    reynolds = torch.zeros(1, 1)
    with torch.no_grad():
        early, _ = model.step(frames, reynolds, torch.full((1, 1), 0.1), T_in=2)
        late, _ = model.step(frames, reynolds, torch.full((1, 1), 0.9), T_in=2)
    assert early.shape == (1, 2, 16, 16, 1)
    assert (early - late).abs().mean() > 1e-3 * early.abs().mean()
