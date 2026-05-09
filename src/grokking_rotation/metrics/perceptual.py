"""VGG-16 cosine perceptual distance and LPIPS wrapper."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

_VGG_MEAN = torch.tensor([0.485, 0.456, 0.406])
_VGG_STD  = torch.tensor([0.229, 0.224, 0.225])

_vgg_net: nn.Module | None = None


def _get_vgg(device: torch.device) -> nn.Module:
    global _vgg_net
    if _vgg_net is None:
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.DEFAULT)
        _vgg_net = nn.Sequential(*list(vgg.features.children())[:18]).eval()
        for p in _vgg_net.parameters():
            p.requires_grad_(False)
    return _vgg_net.to(device)


def _vgg_feat(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    vgg = _get_vgg(device)
    mean = _VGG_MEAN.to(device)[None, :, None, None]
    std  = _VGG_STD.to(device)[None, :, None, None]
    return F.normalize(vgg((x - mean) / std).flatten(1), dim=1)


@torch.no_grad()
def vgg_cosine_dist(pred: torch.Tensor, target: torch.Tensor,
                    device: torch.device) -> float:
    """Mean VGG-16 cosine distance for a batch.

    Args:
        pred: (B, 3, H, W) in [0, 1]
        target: (B, 3, H, W) in [0, 1]

    Returns:
        Scalar float in [0, 2], lower is better.
    """
    fp = _vgg_feat(pred,   device)
    ft = _vgg_feat(target, device)
    return (1.0 - (fp * ft).sum(dim=1)).mean().item()


def vgg_cosine_loss(pred: torch.Tensor, target: torch.Tensor,
                    device: torch.device) -> torch.Tensor:
    """Differentiable version of vgg_cosine_dist for use in training losses."""
    fp = _vgg_feat(pred,   device)
    ft = _vgg_feat(target, device)
    return (1.0 - (fp * ft).sum(dim=1)).mean()


_lpips_net = None


def _get_lpips(device: torch.device):
    global _lpips_net
    if _lpips_net is None:
        import lpips
        _lpips_net = lpips.LPIPS(net="alex").eval()
        for p in _lpips_net.parameters():
            p.requires_grad_(False)
    return _lpips_net.to(device)


@torch.no_grad()
def lpips_dist(pred: torch.Tensor, target: torch.Tensor,
               device: torch.device) -> float:
    """AlexNet-LPIPS distance.  pred/target: (B,3,H,W) in [0,1].

    Internally rescales to [-1,1] as expected by the lpips library.
    """
    net = _get_lpips(device)
    p = pred.to(device) * 2.0 - 1.0
    t = target.to(device) * 2.0 - 1.0
    return net(p, t).mean().item()
