"""View-complexity metric C(o; α) and latent-space geometry utilities."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from grokking_rotation.metrics.perceptual import vgg_cosine_dist


def view_complexity(obj_id: int, coil_dir: Path, device: torch.device,
                    delta_deg: int = 90,
                    img_size: int = 64) -> float:
    """Mean pairwise VGG cosine distance between views delta_deg apart.

    C(o; α) = (1/K) Σ_k  vgg_cosine_dist(v_k, v_{k+α})

    where views are COIL-100 images at angles 0°, 5°, …, 355°.

    Args:
        obj_id:    1-indexed COIL-100 object id.
        coil_dir:  Path to directory containing obj{id}__{angle}.png files.
        device:    Torch device for VGG features.
        delta_deg: Angular separation (must be a multiple of 5).
        img_size:  Resize images to this square size before computing features.

    Returns:
        Float in [0, 2].
    """
    from torchvision import transforms as T
    from PIL import Image

    step = delta_deg // 5
    angles = list(range(0, 360, 5))
    tfm = T.Compose([T.Resize((img_size, img_size)), T.ToTensor()])

    def load(ang: int) -> torch.Tensor:
        p = coil_dir / f"obj{obj_id}__{ang}.png"
        return tfm(Image.open(p).convert("RGB")).unsqueeze(0).to(device)

    dists = []
    for i, ang in enumerate(angles):
        ang_next = angles[(i + step) % len(angles)]
        src = load(ang)
        tgt = load(ang_next)
        dists.append(vgg_cosine_dist(src, tgt, device))

    return float(np.mean(dists))


def circle_score(z_rots: np.ndarray) -> float:
    """PCA circularity: fraction of variance captured by the top-2 PCs.

    Approaches 1.0 when the embeddings lie on a 2D circle.

    Args:
        z_rots: (N, D) array of rotation embeddings.

    Returns:
        Float in [0, 1].
    """
    from sklearn.decomposition import PCA

    pca = PCA().fit(z_rots)
    return float(pca.explained_variance_ratio_[:2].sum())


def id_consistency(mus: np.ndarray) -> float:
    """Mean std of identity latents across views of the same object.

    Args:
        mus: (N_views, D) array of encoder μ outputs for a single object.

    Returns:
        Float; lower means more view-invariant identity encoding.
    """
    return float(np.std(mus, axis=0).mean())


@torch.no_grad()
def compute_z_rot_circle(rot_embedder: torch.nn.Module,
                          device: torch.device) -> np.ndarray:
    """Evaluate a RotationEmbedder at all 72 COIL-100 angles.

    Args:
        rot_embedder: Module mapping (B,) angle tensors → (B, D).
        device:       Torch device.

    Returns:
        (72, D) float32 array.
    """
    rot_embedder.eval()
    angles_deg = np.arange(0, 360, 5)
    z_rots = []
    for ang in angles_deg:
        rad = torch.tensor([ang * math.pi / 180.0],
                           device=device, dtype=torch.float32)
        z_rots.append(rot_embedder(rad).squeeze(0).cpu().float().numpy())
    return np.stack(z_rots)
