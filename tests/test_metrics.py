"""Tests for metrics module."""
import math
import numpy as np
import torch
import pytest

from grokking_rotation.metrics.pixel import mse, psnr, ssim
from grokking_rotation.metrics.geometry import circle_score


def test_mse_identical():
    x = torch.rand(2, 3, 64, 64)
    assert mse(x, x) == pytest.approx(0.0)


def test_mse_positive():
    x = torch.rand(2, 3, 64, 64)
    y = torch.rand(2, 3, 64, 64)
    assert mse(x, y) > 0.0


def test_psnr_identical():
    x = torch.rand(2, 3, 64, 64)
    assert math.isinf(psnr(x, x))


def test_psnr_decreases_with_noise():
    x = torch.rand(2, 3, 64, 64)
    y_close = x + 0.01 * torch.randn_like(x)
    y_far   = x + 0.1  * torch.randn_like(x)
    assert psnr(x, y_close) > psnr(x, y_far)


def test_ssim_identical():
    x = torch.rand(2, 3, 64, 64)
    assert ssim(x, x) == pytest.approx(1.0, abs=1e-4)


def test_ssim_in_range():
    x = torch.rand(2, 3, 64, 64)
    y = torch.rand(2, 3, 64, 64)
    s = ssim(x, y)
    assert -1.0 <= s <= 1.0


def test_circle_score_uniform():
    np.random.seed(42)
    angles = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    z = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    score = circle_score(z)
    assert score > 0.98, f"Expected near-1.0 circle score, got {score:.3f}"


def test_circle_score_gaussian_noise():
    np.random.seed(0)
    z = np.random.randn(72, 32)
    score = circle_score(z)
    assert 0.0 <= score <= 1.0
