"""Copy-source baseline: predict x_t = x_s (no rotation applied)."""
from __future__ import annotations

import torch

from grokking_rotation.metrics.perceptual import vgg_cosine_dist, lpips_dist
from grokking_rotation.metrics.pixel import mse, psnr, ssim


def copy_source_metrics(
    src: torch.Tensor,
    tgt: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate copy-source baseline on a batch.

    Args:
        src:    Source images (B, 3, H, W) in [0, 1].
        tgt:    Target images (B, 3, H, W) in [0, 1].
        device: Torch device for perceptual metrics.

    Returns:
        Dict with keys: mse, psnr, ssim, vgg_cosine, lpips.
    """
    src = src.to(device)
    tgt = tgt.to(device)
    return {
        "mse":        mse(src, tgt),
        "psnr":       psnr(src, tgt),
        "ssim":       ssim(src, tgt),
        "vgg_cosine": vgg_cosine_dist(src, tgt, device),
        "lpips":      lpips_dist(src, tgt, device),
    }
