"""Image transforms for training and evaluation."""
from __future__ import annotations

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image


def get_eval_transform(image_size: int) -> T.Compose:
    """Deterministic resize + center crop for evaluation. Returns [0,1] tensor."""
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.CenterCrop(image_size),
        T.ToTensor(),  # [0, 1]
    ])


def get_train_transform(image_size: int, augment: bool = False) -> T.Compose:
    """Training transform. Returns [0,1] tensor. Augmentation optional."""
    transforms = [
        T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.CenterCrop(image_size),
    ]
    if augment:
        transforms += [
            T.RandomHorizontalFlip(p=0.0),  # disabled: rotation task is not flip-invariant
        ]
    transforms.append(T.ToTensor())  # [0, 1]
    return T.Compose(transforms)


def normalize_to_neg1_1(x: torch.Tensor) -> torch.Tensor:
    """Convert [0,1] tensor to [-1,1] for diffusion models."""
    return x * 2.0 - 1.0


def denormalize_from_neg1_1(x: torch.Tensor) -> torch.Tensor:
    """Convert [-1,1] tensor back to [0,1]."""
    return (x + 1.0) / 2.0


def clamp_to_unit(x: torch.Tensor) -> torch.Tensor:
    """Clamp tensor to [0,1]."""
    return x.clamp(0.0, 1.0)
