"""Device selection utilities."""
from __future__ import annotations

import torch


def get_device(device_str: str = "auto") -> torch.device:
    """Resolve device string. 'auto' picks CUDA > MPS > CPU."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def device_info(device: torch.device) -> dict:
    """Return device info dict for logging."""
    info = {"device": str(device)}
    if device.type == "cuda":
        info["cuda_device_name"] = torch.cuda.get_device_name(device)
        info["cuda_memory_gb"] = round(
            torch.cuda.get_device_properties(device).total_memory / 1e9, 2
        )
    return info
