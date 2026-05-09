"""PairedViewDataset: reads pair manifests and returns (source, target, delta) triples."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from grokking_rotation.data.transforms import get_eval_transform, get_train_transform
from grokking_rotation.utils.logging import get_logger

logger = get_logger(__name__)


class PairedViewDataset(Dataset):
    """
    Dataset for paired-view novel-view synthesis.

    Reads from a pair manifest parquet/csv. Returns dicts with:
        source_image: Tensor [3, H, W] in [0, 1]
        target_image: Tensor [3, H, W] in [0, 1]
        delta_sincos: Tensor [2]  = [sin(delta_rad), cos(delta_rad)]
        delta_rad: Tensor scalar
        true_delta_deg: float
        fed_delta_deg: float  (may differ for angle utilization experiments)
        source_angle_deg: float
        target_angle_deg: float
        object_uid: str
        pair_id: str
        category: str or None
        source_image_path: str
        target_image_path: str
    """

    def __init__(
        self,
        pair_manifest: str | Path | pd.DataFrame,
        image_size: int = 64,
        split: Optional[str] = None,
        train: bool = False,
        augment: bool = False,
    ) -> None:
        """
        Args:
            pair_manifest: path to parquet/csv or DataFrame directly
            image_size: resize images to this square size
            split: if provided, filter manifest to this split
            train: use train transforms (potentially with augmentation)
            augment: enable augmentation (only if train=True)
        """
        if isinstance(pair_manifest, (str, Path)):
            from grokking_rotation.data.manifest import load_pair_manifest
            self.df = load_pair_manifest(pair_manifest)
        else:
            self.df = pair_manifest.reset_index(drop=True)

        if split is not None:
            self.df = self.df[self.df["split"] == split].reset_index(drop=True)
            logger.info(f"Filtered to split='{split}': {len(self.df)} pairs")

        if len(self.df) == 0:
            raise ValueError("Pair manifest is empty after filtering")

        self.image_size = image_size
        if train:
            self.transform = get_train_transform(image_size, augment=augment)
        else:
            self.transform = get_eval_transform(image_size)

        # Pre-check: verify 'fed_delta_deg' column exists (fallback to delta_deg)
        if "fed_delta_deg" not in self.df.columns:
            self.df["fed_delta_deg"] = self.df["delta_deg"]
        if "true_delta_deg" not in self.df.columns:
            self.df["true_delta_deg"] = self.df["delta_deg"]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        source_img = self._load_image(row["source_image_path"])
        target_img = self._load_image(row["target_image_path"])

        # Rotation conditioning from fed_delta_deg (may differ from true_delta_deg)
        fed_delta_deg = float(row["fed_delta_deg"])
        true_delta_deg = float(row["true_delta_deg"])
        fed_delta_rad = math.radians(fed_delta_deg)

        return {
            "source_image": source_img,
            "target_image": target_img,
            "delta_sincos": torch.tensor(
                [math.sin(fed_delta_rad), math.cos(fed_delta_rad)], dtype=torch.float32
            ),
            "delta_rad": torch.tensor(fed_delta_rad, dtype=torch.float32),
            "true_delta_deg": true_delta_deg,
            "fed_delta_deg": fed_delta_deg,
            "source_angle_deg": float(row["source_azimuth_deg"]),
            "target_angle_deg": float(row["target_azimuth_deg"]),
            "object_uid": str(row["object_uid"]),
            "pair_id": str(row["pair_id"]),
            "category": str(row["category"]) if row.get("category") is not None and not _is_na(row.get("category")) else "",
            "source_image_path": str(row["source_image_path"]),
            "target_image_path": str(row["target_image_path"]),
        }

    def _load_image(self, path: str) -> torch.Tensor:
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img)
        except Exception as e:
            raise RuntimeError(f"Failed to load image {path}: {e}") from e


def _is_na(val) -> bool:
    """Check if a value is NA/None/NaN."""
    if val is None:
        return True
    try:
        return math.isnan(float(val))
    except (TypeError, ValueError):
        return False
