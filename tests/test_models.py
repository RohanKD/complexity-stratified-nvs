"""Smoke tests for models and diffusion utilities."""
import math
import torch
import pytest

from grokking_rotation.models.unet import ConditionalUNet
from grokking_rotation.models.vae import ConditionalVAE
from grokking_rotation.models.diffusion import (
    cosine_schedule, q_sample, p_losses, ddim_sample, T_STEPS
)


@pytest.fixture
def device():
    return torch.device("cpu")


def test_unet_forward_shape(device):
    model = ConditionalUNet(base_ch=8, time_emb_dim=32).to(device)
    B = 2
    x_noisy = torch.randn(B, 3, 64, 64)
    x_src   = torch.randn(B, 3, 64, 64)
    delta   = torch.zeros(B)
    t       = torch.zeros(B, dtype=torch.long)
    out = model(x_noisy, x_src, delta, t)
    assert out.shape == (B, 3, 64, 64)


def test_vae_forward_shape(device):
    model = ConditionalVAE().to(device)
    B = 2
    x_s = torch.rand(B, 3, 64, 64)
    dt  = torch.zeros(B)
    out, mu, logvar = model(x_s, dt)
    assert out.shape == (B, 3, 64, 64)
    assert mu.shape == (B, 128)
    assert logvar.shape == (B, 128)


def test_vae_reconstruct_shape(device):
    model = ConditionalVAE().to(device).eval()
    x_s = torch.rand(1, 3, 64, 64)
    dt  = torch.tensor([math.pi / 2])
    out = model.reconstruct(x_s, dt)
    assert out.shape == (1, 3, 64, 64)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_cosine_schedule_length():
    betas, alphas, alpha_bars = cosine_schedule(T_STEPS)
    assert betas.shape == (T_STEPS,)
    assert (betas >= 0).all() and (betas <= 1).all()
    assert (alpha_bars > 0).all() and (alpha_bars <= 1).all()


def test_q_sample_shape(device):
    x0    = torch.rand(4, 3, 64, 64)
    t     = torch.randint(0, T_STEPS, (4,))
    noise = torch.randn_like(x0)
    x_t   = q_sample(x0, t, noise, device)
    assert x_t.shape == x0.shape


def test_p_losses_scalar(device):
    model = ConditionalUNet(base_ch=8, time_emb_dim=32).to(device)
    x0  = torch.rand(2, 3, 64, 64)
    src = torch.rand(2, 3, 64, 64)
    dt  = torch.zeros(2)
    loss = p_losses(model, x0, src, dt, device)
    assert loss.ndim == 0
    assert loss.item() > 0


def test_ddim_sample_shape(device):
    model = ConditionalUNet(base_ch=8, time_emb_dim=32).to(device).eval()
    src = torch.rand(1, 3, 64, 64)
    dt  = torch.tensor([0.5])
    out = ddim_sample(model, src, dt, device, n_steps=2)
    assert out.shape == (1, 3, 64, 64)
    assert out.min() >= 0.0 and out.max() <= 1.0
