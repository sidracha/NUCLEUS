import pytest
import torch

from nucleus.models import get_model


def build_tiny_prior_corrector(num_context_frames: int = 4, num_prior_frames: int = 4):
    return get_model(
        "nucleus2_moe_fm_prior",
        patch_size=4, embed_dim=128, cond_dim=32, moe_intermediate_dim=256, processor_blocks=2,
        num_heads=2, num_experts=4, topk=2, patching="Linear", activation_dtype="float32",
        num_context_frames=num_context_frames, num_prior_frames=num_prior_frames,
    )


def test_corrector_outputs_one_velocity_per_noisy_frame():
    model = build_tiny_prior_corrector()
    batch_size, num_noisy_frames, height, width, num_fields = 2, 4, 32, 32, 4
    model_input = torch.randn(batch_size, 4 + 4 + num_noisy_frames, height, width, num_fields)
    sim_params = torch.randn(batch_size, model.num_sim_params)
    flow_time = torch.rand(batch_size, 1)

    velocity, _ = model.step(model_input, sim_params, flow_time, T_in=8)

    assert velocity.shape == (batch_size, num_noisy_frames, height, width, num_fields)


def test_corrector_rejects_input_without_prior_frames():
    model = build_tiny_prior_corrector()
    model_input = torch.randn(1, 4 + 4, 32, 32, 4)
    sim_params = torch.randn(1, model.num_sim_params)

    with pytest.raises(ValueError):
        model.step(model_input, sim_params, torch.rand(1, 1), T_in=4)
