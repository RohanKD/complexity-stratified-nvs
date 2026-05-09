"""Pixel-level metrics: MSE, PSNR, SSIM."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean squared error, images in [0, 1]."""
    return F.mse_loss(pred, target).item()


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """Peak signal-to-noise ratio in dB."""
    mse_val = F.mse_loss(pred, target).item()
    if mse_val == 0.0:
        return float("inf")
    return 10.0 * math.log10(max_val ** 2 / mse_val)


def ssim(pred: torch.Tensor, target: torch.Tensor,
         window_size: int = 11, k1: float = 0.01,
         k2: float = 0.03, max_val: float = 1.0) -> float:
    """Structural similarity index (mean over batch and channels).

    Implements the standard single-scale SSIM with a Gaussian window.
    """
    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2

    B, C, H, W = pred.shape
    sigma = 1.5

    # Gaussian kernel
    coords = torch.arange(window_size, dtype=torch.float32, device=pred.device)
    coords -= window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = g[:, None] * g[None, :]                       # (ws, ws)
    kernel = kernel.expand(C, 1, window_size, window_size)  # (C, 1, ws, ws)

    pad = window_size // 2

    def conv(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, kernel, padding=pad, groups=C)

    mu_p  = conv(pred)
    mu_t  = conv(target)
    mu_pp = mu_p ** 2
    mu_tt = mu_t ** 2
    mu_pt = mu_p * mu_t

    sig_pp = conv(pred   * pred)   - mu_pp
    sig_tt = conv(target * target) - mu_tt
    sig_pt = conv(pred   * target) - mu_pt

    num  = (2 * mu_pt + c1) * (2 * sig_pt + c2)
    den  = (mu_pp + mu_tt + c1) * (sig_pp + sig_tt + c2)
    return (num / den).mean().item()
