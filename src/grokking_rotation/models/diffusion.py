"""DDPM schedule, forward process, loss, and DDIM sampling."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

T_STEPS = 1000


def cosine_schedule(T: int = T_STEPS):
    """Nichol & Dhariwal improved cosine noise schedule.

    Returns:
        betas, alphas, alpha_bars — each shape (T,).
    """
    steps      = torch.arange(T + 1)
    alpha_bar  = torch.cos(((steps / T + 0.008) / 1.008) * math.pi / 2) ** 2
    alpha_bar  = alpha_bar / alpha_bar[0]
    betas      = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(0, 0.999)
    alphas     = 1 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars


# Pre-computed on CPU; moved to device on first use via index.
_BETAS, _ALPHAS, _ALPHA_BARS = cosine_schedule(T_STEPS)


def q_sample(x0: torch.Tensor, t: torch.Tensor,
             noise: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Sample x_t ~ q(x_t | x_0) via the closed-form forward process."""
    ab = _ALPHA_BARS.to(device)[t][:, None, None, None]
    return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise


def p_losses(model: torch.nn.Module,
             x0: torch.Tensor,
             x_src: torch.Tensor,
             delta_theta: torch.Tensor,
             device: torch.device) -> torch.Tensor:
    """Simple noise-prediction loss L_simple."""
    B = x0.shape[0]
    t     = torch.randint(0, T_STEPS, (B,), device=device)
    noise = torch.randn_like(x0)
    x_t   = q_sample(x0, t, noise, device)
    noise_pred = model(x_t, x_src, delta_theta.float(), t)
    return F.mse_loss(noise_pred, noise)


@torch.no_grad()
def ddim_sample(model: torch.nn.Module,
                x_src: torch.Tensor,
                delta_theta: torch.Tensor,
                device: torch.device,
                img_h: int = 64,
                img_w: int = 64,
                n_steps: int = 20) -> torch.Tensor:
    """Deterministic DDIM reverse process.

    Args:
        model:       ConditionalUNet.
        x_src:       Source image (B, 3, H, W) in [0, 1].
        delta_theta: Rotation delta in radians, shape (B,) or scalar.
        device:      Torch device.
        img_h/img_w: Spatial dimensions (must match training).
        n_steps:     Number of DDIM denoising steps.

    Returns:
        Generated image (B, 3, H, W) in [0, 1].
    """
    B  = x_src.shape[0]
    x  = torch.randn(B, 3, img_h, img_w, device=device)
    ts = torch.linspace(T_STEPS - 1, 0, n_steps + 1).long().tolist()

    for i in range(n_steps):
        t_now  = torch.full((B,), ts[i],     device=device, dtype=torch.long)
        t_next = torch.full((B,), ts[i + 1], device=device, dtype=torch.long)
        ab_now  = _ALPHA_BARS.to(device)[t_now[:1]]
        ab_next = _ALPHA_BARS.to(device)[t_next[:1]]

        eps    = model(x, x_src, delta_theta.float(), t_now)
        x0_hat = ((x - (1 - ab_now).sqrt() * eps) / ab_now.sqrt()).clamp(-1, 1)
        x      = ab_next.sqrt() * x0_hat + (1 - ab_next).sqrt() * eps

    return x.clamp(0, 1)
