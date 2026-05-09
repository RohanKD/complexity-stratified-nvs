"""DINOv2-based nearest-neighbour retrieval baseline."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms as T
from PIL import Image

from grokking_rotation.metrics.perceptual import vgg_cosine_dist

_DINO_MEAN = [0.485, 0.456, 0.406]
_DINO_STD  = [0.229, 0.224, 0.225]
_DINO_TFM  = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(_DINO_MEAN, _DINO_STD),
])


class NNRetrieval:
    """Nearest-neighbour retrieval using DINOv2-ViT-S/14 features.

    Usage::

        nn = NNRetrieval(device)
        nn.build_library(train_ids, coil_dir)
        pred = nn.retrieve(src_img_tensor, delta_deg)
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._dino  = self._load_dino()
        self._lib_feats: torch.Tensor | None  = None
        self._lib_obj_ids: list[int] | None   = None

    def _load_dino(self) -> torch.nn.Module:
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                              verbose=False)
        dino = dino.to(self.device).eval()
        for p in dino.parameters():
            p.requires_grad_(False)
        return dino

    @torch.no_grad()
    def _encode(self, img_pil: Image.Image) -> torch.Tensor:
        t = _DINO_TFM(img_pil).unsqueeze(0).to(self.device)
        return F.normalize(self._dino(t).squeeze(0), dim=0)

    def build_library(self, train_ids: list[int],
                       coil_dir: Path, angle: int = 0) -> None:
        """Build feature library from training objects at the given angle."""
        feats, oids = [], []
        for oid in train_ids:
            p = coil_dir / f"obj{oid}__{angle}.png"
            if not p.exists():
                continue
            feats.append(self._encode(Image.open(p).convert("RGB")))
            oids.append(oid)
        self._lib_feats   = torch.stack(feats)
        self._lib_obj_ids = oids

    @torch.no_grad()
    def retrieve_obj_id(self, src_pil: Image.Image) -> int:
        """Return the training object id most similar to the source image."""
        assert self._lib_feats is not None, "Call build_library first."
        q = self._encode(src_pil)
        sims = self._lib_feats @ q
        return self._lib_obj_ids[sims.argmax().item()]


def build_dino_retrieval(
    train_ids: list[int],
    test_loader,
    coil_dir: Path,
    device: torch.device,
    delta_deg: int = 90,
    img_size: int = 64,
) -> "pd.DataFrame":
    """Run full NN-retrieval evaluation and return a per-sample DataFrame.

    Returns DataFrame with columns: obj_id, quartile, copy_src, dino_nn.
    """
    import pandas as pd

    tfm = T.Compose([T.Resize((img_size, img_size)), T.ToTensor()])
    nn  = NNRetrieval(device)
    nn.build_library(train_ids, coil_dir)

    rows = []
    for batch in test_loader:
        src = batch["source"].to(device)
        tgt = batch["target"].to(device)

        for i, oid in enumerate(batch["object_id"].tolist()):
            ang_src = batch.get("angle_src", [0] * len(src))
            if hasattr(ang_src, "__getitem__"):
                ang_s = int(ang_src[i]) if not isinstance(ang_src, int) else ang_src
            else:
                ang_s = 0

            src_pil = T.ToPILImage()(src[i].cpu())
            nn_oid  = nn.retrieve_obj_id(src_pil)

            ang_tgt = (ang_s + delta_deg) % 360
            nn_tgt_path = coil_dir / f"obj{nn_oid}__{ang_tgt}.png"
            if not nn_tgt_path.exists():
                continue

            nn_tgt = tfm(Image.open(nn_tgt_path).convert("RGB")).unsqueeze(0).to(device)
            rows.append({
                "obj_id":   oid,
                "copy_src": vgg_cosine_dist(src[i:i+1], tgt[i:i+1], device),
                "dino_nn":  vgg_cosine_dist(nn_tgt,     tgt[i:i+1], device),
            })

    return pd.DataFrame(rows)
