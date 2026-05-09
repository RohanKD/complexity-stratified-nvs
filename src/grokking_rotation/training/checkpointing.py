"""Checkpoint save/load utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step":      step,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metadata":  metadata or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def load_model_weights(path: Path, model: torch.nn.Module,
                        device: torch.device | None = None) -> None:
    """Load only model weights (handles both bare state_dict and full checkpoint)."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        model.load_state_dict(payload["model"])
    else:
        model.load_state_dict(payload)
